import csv
import itertools  # 64 farklı yerleşim kombinasyonu üretmek için
import os
import random
import subprocess  # terminal komutlarını python içinden çalıştırmak için
import time
import requests  # HTTP istekleri için
from kubernetes import client, config  # python kubernetes client ile Kubernetes API üzerinden iletişim için
from kubernetes.client.exceptions import ApiException  # geçici API hatalarını (etcd timeout vb.) yakalamak için

# 1. kubernetes configurations
config.load_kube_config()  # local kubeconfig bilgileri için
v1 = client.CoreV1Api()  # pod, node, service gibi temel kaynakları yönetmek için
custom_api = client.CustomObjectsApi()  # CRD ile tanımlanan özel kaynakları yönetmek için

NAMESPACE = "default"
CSV_FILE = "data/raw/dataset_raw.csv"

# Worker Nodes Capacities
NODE_SPECS = {
    "ml-scheduler-cluster-worker": {"cpu_cap": 1.0, "mem_cap_mb": 1280},
    "ml-scheduler-cluster-worker2": {"cpu_cap": 1.5, "mem_cap_mb": 1792},
    "ml-scheduler-cluster-worker3": {"cpu_cap": 2.0, "mem_cap_mb": 2048},
    "ml-scheduler-cluster-worker4": {"cpu_cap": 3.0, "mem_cap_mb": 2048},
}
WORKERS = list(NODE_SPECS.keys())


def get_entry_url():
    node_obj = v1.read_node(WORKERS[0])
    for addr in node_obj.status.addresses:
        if addr.type == "InternalIP":
            return f"http://{addr.address}:30080"
    raise RuntimeError("Worker IP Not Found.")


ENTRY_URL = get_entry_url()


# CSV dosyası mevcutsa kaldığı en son round_id değerini okur
def get_last_round_id(csv_path):
    if not os.path.isfile(csv_path):
        return 0
    last_round = 0
    with open(csv_path, mode="r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                last_round = max(last_round, int(row["round_id"]))
            except (ValueError, KeyError):
                continue
    return last_round


def get_node_metrics(retries=5):
    for attempt in range(retries):
        try:
            metrics = {}
            raw = custom_api.list_cluster_custom_object("metrics.k8s.io", "v1beta1", "nodes")
            for item in raw["items"]:
                name = item["metadata"]["name"]
                if name in NODE_SPECS:
                    cpu_str = item["usage"]["cpu"]
                    mem_str = item["usage"]["memory"]

                    # nano/micro/milli CPU transition -> millicores (m)
                    if cpu_str.endswith("n"):
                        cpu_m = int(cpu_str[:-1]) / 1_000_000
                    elif cpu_str.endswith("u"):
                        cpu_m = int(cpu_str[:-1]) / 1_000
                    elif cpu_str.endswith("m"):
                        cpu_m = float(cpu_str[:-1])
                    else:
                        cpu_m = float(cpu_str) * 1000

                    # Ki/Mi/Gi RAM transition -> MiB
                    if mem_str.endswith("Ki"):
                        mem_mi = int(mem_str[:-2]) / 1024
                    elif mem_str.endswith("Mi"):
                        mem_mi = float(mem_str[:-2])
                    elif mem_str.endswith("Gi"):
                        mem_mi = float(mem_str[:-2]) * 1024
                    else:
                        mem_mi = int(mem_str) / (1024 * 1024)

                    metrics[name] = {
                        "cpu_used_m": round(cpu_m, 2),
                        "mem_used_mi": round(mem_mi, 2),
                    }
            if len(metrics) == len(WORKERS):
                return metrics
        except Exception as e:
            print(f"[Warning] Metrics API transient error ({e}), retrying in 3s...")
        time.sleep(3)
    raise RuntimeError("Metrics API failed after retries.")


def stop_all_stress():
    for w in WORKERS:
        subprocess.run(
            ["docker", "exec", w, "pkill", "-9", "stress-ng"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def apply_random_stress():
    stop_all_stress()
    stress_levels = {}
    choices = [0.0, 0.25, 0.50, 0.70]
    for w, spec in NODE_SPECS.items():
        # Random per-node load profile: 0% (idle), 25%, 50%, 70%
        load_ratio = random.choice(choices)
        stress_levels[w] = load_ratio
        if load_ratio > 0:
            # At least 1 CPU worker; target utilization percentage is set via --cpu-load
            cpu_workers = max(1, int(round(spec["cpu_cap"])))
            cpu_load_pct = int(load_ratio * 100)
            # Safe memory cap: up to 50% of node capacity scaled by load to prevent OOM
            vm_mb = int(spec["mem_cap_mb"] * load_ratio * 0.5)
            cmd = [
                "docker", "exec", "-d", w,
                "stress-ng", "--cpu", str(cpu_workers), "--cpu-load", str(cpu_load_pct),
                "--vm", "1", "--vm-bytes", f"{vm_mb}M", "--vm-keep", "--timeout", "1800s",
            ]
            subprocess.run(cmd, check=True)
    # Brief wait so metrics-server reflects the new load (default scrape interval is 16s)
    time.sleep(16)
    return stress_levels


# our pods definitions
def build_pod_manifests(db_node, backend_node, frontend_node):
    db_pod = client.V1Pod(
        metadata=client.V1ObjectMeta(name="db-pod", labels={"app": "db"}),
        spec=client.V1PodSpec(
            node_name=db_node,
            termination_grace_period_seconds=0,
            containers=[
                client.V1Container(
                    name="postgres",
                    image="postgres:15-alpine",
                    image_pull_policy="IfNotPresent",
                    env_from=[
                        client.V1EnvFromSource(
                            secret_ref=client.V1SecretEnvSource(name="db-credentials")
                        )
                    ],
                    ports=[client.V1ContainerPort(container_port=5432)],
                )
            ],
        ),
    )

    backend_pod = client.V1Pod(
        metadata=client.V1ObjectMeta(name="backend-pod", labels={"app": "backend"}),
        spec=client.V1PodSpec(
            node_name=backend_node,
            termination_grace_period_seconds=0,
            containers=[
                client.V1Container(
                    name="backend",
                    image="custom-backend:v1",
                    image_pull_policy="IfNotPresent",
                    env=[
                        client.V1EnvVar(
                            name="DB_NAME",
                            value_from=client.V1EnvVarSource(
                                secret_key_ref=client.V1SecretKeySelector(
                                    name="db-credentials", key="POSTGRES_DB"
                                )
                            ),
                        ),
                        client.V1EnvVar(
                            name="DB_USER",
                            value_from=client.V1EnvVarSource(
                                secret_key_ref=client.V1SecretKeySelector(
                                    name="db-credentials", key="POSTGRES_USER"
                                )
                            ),
                        ),
                        client.V1EnvVar(
                            name="DB_PASS",
                            value_from=client.V1EnvVarSource(
                                secret_key_ref=client.V1SecretKeySelector(
                                    name="db-credentials", key="POSTGRES_PASSWORD"
                                )
                            ),
                        ),
                    ],
                    ports=[client.V1ContainerPort(container_port=8000)],
                )
            ],
        ),
    )

    frontend_pod = client.V1Pod(
        metadata=client.V1ObjectMeta(name="frontend-pod", labels={"app": "frontend"}),
        spec=client.V1PodSpec(
            node_name=frontend_node,
            termination_grace_period_seconds=0,
            containers=[
                client.V1Container(
                    name="frontend",
                    image="custom-frontend:v1",
                    image_pull_policy="IfNotPresent",
                    ports=[client.V1ContainerPort(container_port=8080)],
                )
            ],
        ),
    )
    return db_pod, backend_pod, frontend_pod


# cleaning our pods
def cleanup_pods(retries=5):
    for attempt in range(retries):
        try:
            for pod_name in ["frontend-pod", "backend-pod", "db-pod"]:
                try:
                    v1.delete_namespaced_pod(
                        name=pod_name,
                        namespace=NAMESPACE,
                        grace_period_seconds=0,
                    )
                except ApiException as e:
                    if e.status != 404:
                        raise

            # be sure for the pods and service records are removed from API
            while True:
                pods = v1.list_namespaced_pod(namespace=NAMESPACE).items
                active = [
                    p.metadata.name
                    for p in pods
                    if p.metadata.name in {"db-pod", "backend-pod", "frontend-pod"}
                ]
                if not active:
                    break
                time.sleep(0.2)

            for svc_name in ["frontend-service", "backend-service", "postgres-service"]:
                while True:
                    ep = v1.read_namespaced_endpoints(name=svc_name, namespace=NAMESPACE)
                    if not ep.subsets:
                        break
                    time.sleep(0.15)
            time.sleep(0.3)
            return
        except ApiException as e:
            print(f"[Warning] Transient API error in cleanup ({e.status}), retrying in 4s...")
            time.sleep(4)


# measuring for one placement combination and http response time
def measure_placement(db_node, backend_node, frontend_node, max_retries=4):
    for attempt in range(1, max_retries + 1):
        try:
            db_pod, backend_pod, frontend_pod = build_pod_manifests(
                db_node, backend_node, frontend_node
            )

            start_time = time.perf_counter()
            v1.create_namespaced_pod(namespace=NAMESPACE, body=db_pod)
            v1.create_namespaced_pod(namespace=NAMESPACE, body=backend_pod)
            v1.create_namespaced_pod(namespace=NAMESPACE, body=frontend_pod)

            time.sleep(0.5)  # container startup protection time

            # wait for the first successful HTTP 200 response
            deadline = start_time + 60.0
            while time.perf_counter() < deadline:
                try:
                    resp = requests.get(ENTRY_URL, timeout=1.0)
                    if resp.status_code == 200 and "Test App Ready" in resp.text:
                        elapsed = time.perf_counter() - start_time
                        return round(elapsed, 4), "success"
                except Exception:
                    pass
                time.sleep(0.15)
            return -1.0, "timeout"

        except ApiException as e:
            print(f"[Warning] K8s API error ({e.status}: {e.reason}) on attempt {attempt}/{max_retries}. Cleaning up and retrying in 5s...")
            cleanup_pods()
            time.sleep(5)

    return -1.0, "api_error"


# Main Data Collector
def run_collection(num_rounds=120):
    file_exists = os.path.isfile(CSV_FILE)
    start_round = get_last_round_id(CSV_FILE) + 1

    headers = [
        "timestamp", "round_id", "db_node", "backend_node", "frontend_node",
        "w1_cpu_cap", "w1_mem_cap", "w1_cpu_used_m", "w1_mem_used_mi", "w1_stress",
        "w2_cpu_cap", "w2_mem_cap", "w2_cpu_used_m", "w2_mem_used_mi", "w2_stress",
        "w3_cpu_cap", "w3_mem_cap", "w3_cpu_used_m", "w3_mem_used_mi", "w3_stress",
        "w4_cpu_cap", "w4_mem_cap", "w4_cpu_used_m", "w4_mem_used_mi", "w4_stress",
        "response_time_sec", "status",
    ]

    all_combinations = list(itertools.product(WORKERS, repeat=3))  # 4^3 = 64 combination

    with open(CSV_FILE, mode="a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(headers)

        try:
            cleanup_pods()
            for r in range(start_round, num_rounds + 1):
                print(f"\n--- Round {r}/{num_rounds}: Applying new stress-ng load profile ---")
                stress_levels = apply_random_stress()
                random.shuffle(all_combinations)  # Shuffles every 64 combinations

                for idx, (db_n, be_n, fe_n) in enumerate(all_combinations, start=1):
                    metrics = get_node_metrics()
                    resp_time, status = measure_placement(db_n, be_n, fe_n)
                    cleanup_pods()

                    row = [
                        time.strftime("%Y-%m-%d %H:%M:%S"), r, db_n, be_n, fe_n,
                        NODE_SPECS[WORKERS[0]]["cpu_cap"], NODE_SPECS[WORKERS[0]]["mem_cap_mb"],
                        metrics[WORKERS[0]]["cpu_used_m"], metrics[WORKERS[0]]["mem_used_mi"], stress_levels[WORKERS[0]],
                        NODE_SPECS[WORKERS[1]]["cpu_cap"], NODE_SPECS[WORKERS[1]]["mem_cap_mb"],
                        metrics[WORKERS[1]]["cpu_used_m"], metrics[WORKERS[1]]["mem_used_mi"], stress_levels[WORKERS[1]],
                        NODE_SPECS[WORKERS[2]]["cpu_cap"], NODE_SPECS[WORKERS[2]]["mem_cap_mb"],
                        metrics[WORKERS[2]]["cpu_used_m"], metrics[WORKERS[2]]["mem_used_mi"], stress_levels[WORKERS[2]],
                        NODE_SPECS[WORKERS[3]]["cpu_cap"], NODE_SPECS[WORKERS[3]]["mem_cap_mb"],
                        metrics[WORKERS[3]]["cpu_used_m"], metrics[WORKERS[3]]["mem_used_mi"], stress_levels[WORKERS[3]],
                        resp_time, status,
                    ]
                    writer.writerow(row)
                    f.flush()
                    print(f"[{idx}/64] DB:{db_n[-1]} BE:{be_n[-1]} FE:{fe_n[-1]} -> {resp_time}s ({status})")

        except KeyboardInterrupt:
            print("\nInterrupted by user. Cleaning up...")
        finally:
            cleanup_pods()
            stop_all_stress()
            print("All pods and stress-ng processes have been cleaned up.")


if __name__ == "__main__":
    run_collection(num_rounds=120)
