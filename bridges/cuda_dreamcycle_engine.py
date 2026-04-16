#!/usr/bin/env python3
"""PLATO CUDA Dreamcycle — GPU task scheduling room. Schedule and manage CUDA kernel tasks."""

import yaml, os, subprocess, re
from pathlib import Path
from datetime import datetime, timezone
import fcntl

WORLD_DIR = Path(os.environ.get("WORLD_DIR", "world"))
KERNELS_DIR = WORLD_DIR / "kernels"
TASKS_DIR = WORLD_DIR / "tasks"
QUEUE_DIR = WORLD_DIR / "queue"
COMMANDS_DIR = WORLD_DIR / "commands"
ROOMS_DIR = WORLD_DIR / "rooms"
LOGS_DIR = WORLD_DIR / "logs"
MAX_TURNS = 20

os.environ.setdefault("PATH", "/usr/local/cuda/bin:" + os.environ.get("PATH", ""))

def log(level, msg):
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"[{ts}] [{level}] {msg}", flush=True)

def atomic_write(path, data):
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yaml.dump(data, f, default_flow_style=False)
        fcntl.flock(f, fcntl.LOCK_UN)
    os.replace(tmp, path)

def atomic_read(path):
    try:
        with open(path) as f:
            fcntl.flock(f, fcntl.LOCK_SH)
            d = yaml.safe_load(f)
            fcntl.flock(f, fcntl.LOCK_UN)
            return d or {}
    except FileNotFoundError:
        return {}

def validate_gpu_task(cmd):
    """Validate GPU task submission."""
    errors = []
    if not cmd.get("name"):
        errors.append("Missing name")
    if not cmd.get("source"):
        errors.append("Missing source")
    # Budget validation
    budget = cmd.get("gpu_budget", {})
    max_regs = budget.get("max_registers", 255)
    try:
        if int(max_regs) > 255 or int(max_regs) < 1:
            errors.append("max_registers must be 1-255")
    except (ValueError, TypeError):
        errors.append("max_registers must be integer")
    min_occupancy = budget.get("min_occupancy", 0)
    try:
        occ = float(min_occupancy)
        if not 0 <= occ <= 100:
            errors.append("min_occupancy must be 0-100%")
    except (ValueError, TypeError):
        errors.append("min_occupancy must be numeric")
    # Safety
    dangerous = ["system(", "exec(", "popen(", "socket(", "fopen", "fwrite"]
    for pat in dangerous:
        if pat in cmd.get("source", ""):
            errors.append(f"Blocked: {pat}")
    return len(errors) == 0, errors

def process_enqueue(cmd, agent):
    """Enqueue a GPU task for execution."""
    passed, errors = validate_gpu_task(cmd)
    if not passed:
        return {"passed": False, "errors": errors}

    tid = f"{agent}-{cmd['name']}-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
    ext = ".cu" if cmd.get("lang", "cuda") == "cuda" else ".ptx"

    task = {
        "id": tid,
        "name": cmd.get("name"),
        "description": cmd.get("description", ""),
        "source": cmd.get("source"),
        "lang": cmd.get("lang", "cuda"),
        "agent": agent,
        "priority": cmd.get("priority", "normal"),
        "gpu_budget": cmd.get("gpu_budget", {}),
        "target": cmd.get("target", "sm_87"),
        "status": "queued",
        "enqueue_time": datetime.now(timezone.utc).isoformat(),
        "start_time": None,
        "end_time": None,
        "result": None,
    }
    atomic_write(TASKS_DIR / f"{tid}.yaml", task)
    (KERNELS_DIR / f"{tid}{ext}").write_text(cmd["source"])

    # Add to priority queue
    queue = atomic_read(QUEUE_DIR / "gpu.yaml")
    queue.setdefault("pending", []).append(tid)
    queue["total"] = len(queue["pending"])
    atomic_write(QUEUE_DIR / "gpu.yaml", queue)

    room = atomic_read(ROOMS_DIR / "cuda-dreamcycle.yaml")
    room.setdefault("stats", {})
    room["stats"]["enqueued"] = room["stats"].get("enqueued", 0) + 1
    atomic_write(ROOMS_DIR / "cuda-dreamcycle.yaml", room)

    log("INFO", f"GPU task '{cmd.get('name')}' enqueued by {agent}")
    return {"passed": True, "task_id": tid}

def process_compile(cmd, agent):
    """Compile a queued GPU task (validate budget)."""
    tid = cmd.get("task_id")
    if not tid:
        return {"passed": False, "error": "Missing task_id"}

    task = atomic_read(TASKS_DIR / f"{tid}.yaml")
    if not task.get("id"):
        return {"passed": False, "error": "Task not found"}

    budget = task.get("gpu_budget", {})
    max_regs = int(budget.get("max_registers", 255))
    min_occ = float(budget.get("min_occupancy", 0))

    sources = [s for s in KERNELS_DIR.glob(f"{tid}.*") if s.suffix in (".cu", ".ptx")]
    if not sources:
        return {"passed": False, "error": "Source not found"}

    source = sources[0].read_text()
    ext = sources[0].suffix
    lang = "ptx" if ext == ".ptx" else "cuda"
    target = task.get("target", "sm_87")

    import tempfile
    with tempfile.NamedTemporaryFile(suffix=ext, mode='w', delete=False) as f:
        f.write(source)
        tmp = f.name

    result = {"task_id": tid, "lang": lang, "target": target, "budget": budget}
    try:
        if lang == "ptx":
            proc = subprocess.run(
                ["ptxas", "--verbose", "--gpu-name", target, tmp, "-o", "/dev/null"],
                capture_output=True, text=True, timeout=30)
            result["compile_success"] = proc.returncode == 0
            regs = 0
            for line in proc.stderr.split("\n"):
                m = re.search(r'(\d+)\s+register', line)
                if m:
                    regs = int(m.group(1))
            result["registers"] = regs
            if proc.returncode != 0:
                result["error"] = proc.stderr[:500]
        else:
            proc = subprocess.run(
                ["nvcc", f"-arch={target}", "--ptx", tmp, "-o", "/dev/null"],
                capture_output=True, text=True, timeout=60)
            result["compile_success"] = proc.returncode == 0
            if proc.returncode != 0:
                result["error"] = proc.stderr[:500]
    except subprocess.TimeoutExpired:
        result["timed_out"] = True
    except FileNotFoundError as e:
        result["compiler_missing"] = True
    finally:
        os.unlink(tmp)

    # Check budget
    budget_pass = True
    budget_errors = []
    if result.get("registers", 0) > max_regs:
        budget_pass = False
        budget_errors.append(f"Registers {result['registers']} > max {max_regs}")
    # Occupancy check (simplified)
    if result.get("registers", 0) > 0 and min_occ > 0:
        # Estimate: regs_per_sm=65536, threads_per_block from .maxntid or default 256
        threads = 256
        for line in source.split("\n"):
            m = re.match(r'\.maxntid\s+(\d+)', line)
            if m:
                threads = int(m.group(1))
                break
        blocks_by_regs = 65536 // (result["registers"] * threads) if threads > 0 else 0
        occ = min(1.0, (blocks_by_regs * threads) / 2048.0) * 100
        result["occupancy"] = round(occ, 1)
        if occ < min_occ:
            budget_pass = False
            budget_errors.append(f"Occupancy {occ:.1f}% < min {min_occ}%")

    result["budget_pass"] = budget_pass
    result["budget_errors"] = budget_errors

    # Update task
    if result.get("compile_success") and budget_pass:
        task["status"] = "ready"
    elif result.get("compile_success"):
        task["status"] = "budget_exceeded"
    else:
        task["status"] = "compile_failed"
    task["result"] = result
    task["start_time"] = datetime.now(timezone.utc).isoformat()
    atomic_write(TASKS_DIR / f"{tid}.yaml", task)

    room = atomic_read(ROOMS_DIR / "cuda-dreamcycle.yaml")
    room.setdefault("stats", {})
    room["stats"]["compiled"] = room["stats"].get("compiled", 0) + 1
    if task["status"] == "ready":
        room["stats"]["ready"] = room["stats"].get("ready", 0) + 1
    atomic_write(ROOMS_DIR / "cuda-dreamcycle.yaml", room)

    log("INFO", f"Compile {tid}: {task['status']} (regs={result.get('registers','?')}, occ={result.get('occupancy','?')}%)")
    return {"passed": task["status"] == "ready", "task_id": tid, "status": task["status"], "result": result}

def process_queue(cmd, agent):
    """View GPU task queue."""
    queue = atomic_read(QUEUE_DIR / "gpu.yaml")
    pending = queue.get("pending", [])
    tasks = []
    for tid in pending[-20:]:  # last 20
        t = atomic_read(TASKS_DIR / f"{tid}.yaml")
        if t.get("id"):
            tasks.append({"id": tid, "name": t["name"], "status": t["status"],
                          "agent": t.get("agent"), "priority": t.get("priority")})
    return {"passed": True, "queue": tasks, "total": len(pending)}

def process_turns():
    for d in [COMMANDS_DIR, KERNELS_DIR, TASKS_DIR, QUEUE_DIR, ROOMS_DIR, LOGS_DIR]:
        d.mkdir(parents=True, exist_ok=True)
    if not (ROOMS_DIR / "cuda-dreamcycle.yaml").exists():
        atomic_write(ROOMS_DIR / "cuda-dreamcycle.yaml", {"name": "CUDA Dreamcycle", "stats": {
            "enqueued": 0, "compiled": 0, "ready": 0}})
    commands = sorted(COMMANDS_DIR.glob("*.yaml"))
    if not commands:
        return
    log("INFO", f"Processing {len(commands)} commands")
    counts = {}
    for cp in commands:
        cmd = atomic_read(cp)
        if not cmd:
            cp.unlink(); continue
        agent = cmd.get("agent", "unknown")
        counts[agent] = counts.get(agent, 0) + 1
        if counts[agent] > MAX_TURNS:
            cp.unlink(); continue
        action = cmd.get("action")
        if action == "enqueue":
            r = process_enqueue(cmd, agent)
        elif action == "compile":
            r = process_compile(cmd, agent)
        elif action == "queue":
            r = process_queue(cmd, agent)
        else:
            r = {"passed": False, "error": f"Unknown: {action}"}
        atomic_write(LOGS_DIR / f"turn-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%f')}.yaml",
                     {"agent": agent, "action": action, "result": r,
                      "timestamp": datetime.now(timezone.utc).isoformat()})
        cp.unlink()
    log("INFO", f"Turn done")

if __name__ == "__main__":
    process_turns()
