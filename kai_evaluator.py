"""
Kai Evolve Evaluator for Parameter Golf
Sends evolved training scripts to the Modal 8×H100 endpoint for real evaluation.

This runs inside Kai's sandbox. It:
1. Receives the evolved Hyperparameters code (lines 27-86)
2. Splices it into the full rank #1 training script
3. POSTs to our Modal endpoint for real 8×H100 training
4. Returns fitness score based on val_bpb
"""

import json
import os
import re
import sys
import urllib.request
import urllib.error

# ---------------------------------------------------------------------------
# Config — Modal endpoint URL + auth token (passed via Kai userSecrets)
# ---------------------------------------------------------------------------
MODAL_ENDPOINT_URL = os.environ.get("MODAL_ENDPOINT_URL", "")
MODAL_AUTH_TOKEN = os.environ.get("MODAL_AUTH_TOKEN", "")

# The base training script (rank #1 submission) embedded as a constant
# Kai's sandbox has the repo, so we read from it
BASE_SCRIPT_PATH = "records/track_10min_16mb/2026-03-22_11L_EMA_GPTQ-lite_warmdown3500_QAT015_1.1233/train_gpt.py"
EVOLVE_FROM = 27  # 1-indexed, inclusive
EVOLVE_TO = 86    # 1-indexed, inclusive


def read_base_script():
    with open(BASE_SCRIPT_PATH) as f:
        return f.readlines()


def splice_evolved_code(base_lines, evolved_code):
    """Replace lines EVOLVE_FROM..EVOLVE_TO with evolved hyperparameters."""
    before = base_lines[:EVOLVE_FROM - 1]
    after = base_lines[EVOLVE_TO:]
    evolved_lines = evolved_code.rstrip("\n").split("\n")
    evolved_lines = [line + "\n" for line in evolved_lines]
    return "".join(before + evolved_lines + after)


def validate_quick(evolved_code):
    """Fast static checks before sending to GPU."""
    if "class Hyperparameters" not in evolved_code:
        return False, "Missing 'class Hyperparameters'"

    required = ["num_layers", "model_dim", "num_heads", "vocab_size",
                 "train_seq_len", "max_wallclock_seconds"]
    for param in required:
        if param not in evolved_code:
            return False, f"Missing required param: {param}"

    try:
        compile(evolved_code, "<evolved>", "exec")
    except SyntaxError as e:
        return False, f"Syntax error: {e}"

    # Rough artifact size check
    layers_m = re.search(r'num_layers.*?(\d+)', evolved_code)
    dim_m = re.search(r'model_dim.*?(\d+)', evolved_code)
    if layers_m and dim_m:
        layers = int(layers_m.group(1))
        dim = int(dim_m.group(1))
        est_bytes = (layers * 4 * dim * dim + dim * 1024) * 0.85
        if est_bytes > 16_000_000:
            return False, f"Estimated artifact ~{est_bytes/1e6:.1f}MB > 16MB"

    return True, "OK"


def call_modal_endpoint(full_script, seed=1337):
    """POST to the Modal web endpoint and return result dict."""
    if not MODAL_ENDPOINT_URL:
        return {"error": "MODAL_ENDPOINT_URL not set"}

    payload = json.dumps({
        "code": full_script,
        "seed": seed,
        "token": MODAL_AUTH_TOKEN,
    }).encode("utf-8")

    req = urllib.request.Request(
        MODAL_ENDPOINT_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=1200) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        return {"error": f"HTTP {e.code}: {body[:500]}"}
    except Exception as e:
        return {"error": str(e)}


def evaluate(evolved_code):
    """
    Main entry point for Kai Evolve.
    Returns: {"score": float, "details": dict}
    """
    # Quick validation
    valid, reason = validate_quick(evolved_code)
    if not valid:
        return {"score": 0.0, "details": {"error": reason, "stage": "validation"}}

    # Splice into full script
    try:
        base_lines = read_base_script()
        full_script = splice_evolved_code(base_lines, evolved_code)
    except Exception as e:
        return {"score": 0.0, "details": {"error": f"Splice failed: {e}", "stage": "splice"}}

    # Verify full script is valid Python
    try:
        compile(full_script, "<full_script>", "exec")
    except SyntaxError as e:
        return {"score": 0.0, "details": {"error": f"Full script syntax error: {e}", "stage": "compile"}}

    # Call Modal endpoint
    result = call_modal_endpoint(full_script)

    if result.get("error") and not result.get("val_bpb"):
        return {"score": 0.0, "details": result}

    val_bpb = result.get("val_bpb")
    if val_bpb is None or val_bpb <= 0:
        return {"score": 0.0, "details": result}

    # Fitness: higher = better. val_bpb ~1.10-1.30 maps to score ~0.70-0.90
    score = round(max(0.0, 2.0 - val_bpb), 6)

    return {
        "score": score,
        "details": {
            "val_bpb": val_bpb,
            "val_loss": result.get("val_loss"),
            "duration": result.get("duration"),
            "artifact_bytes": result.get("artifact_bytes"),
        }
    }


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    base_lines = read_base_script()
    original = "".join(base_lines[EVOLVE_FROM - 1:EVOLVE_TO])
    print("Testing with original hyperparameters...")
    print(f"MODAL_ENDPOINT_URL = {MODAL_ENDPOINT_URL}")
    result = evaluate(original)
    print(json.dumps(result, indent=2))
