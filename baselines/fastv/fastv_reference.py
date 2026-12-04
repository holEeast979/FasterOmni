"""Independent references bound to vendored official FastV HF token-drop code."""
from pathlib import Path
import ast
import copy
import hashlib
import os

import torch

UPSTREAM_COMMIT = 'd1659729b5bf1be225e99ee15783deeea80f63b1'
CORE = Path(os.environ.get("FASTEROMNI_FASTV_SOURCE", Path(__file__).resolve().parent/'vendor/FastV/src/FastV/llava-hf/transformers/src/transformers/models/llama/modeling_llama.py'))
CORE_SHA256 = '48dfd9351aafede82ccc15bbb772571293a0669e0b7051572dc344c8a40e0726'


def official_keep_indices(attention, visual_start, visual_count, keep_ratio):
    """Execute the actual upstream AST ranking/drop block, without its model."""
    if hashlib.sha256(CORE.read_bytes()).hexdigest() != CORE_SHA256:
        raise RuntimeError('Pinned official FastV source SHA changed')
    tree = ast.parse(CORE.read_text())
    assignments = []
    wanted = {'last_layer_attention_avg', 'last_layer_attention_avg_last_tok',
              'last_layer_attention_avg_last_tok_image', 'top_attention_rank_index', 'keep_indexs'}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and 1070 <= node.lineno <= 1086:
            if isinstance(node.targets[0], ast.Name) and node.targets[0].id in wanted:
                assignments.append(copy.deepcopy(node))
    if len(assignments) != 6:
        raise RuntimeError('Pinned official token-drop AST source changed')
    namespace = dict(torch=torch, last_layer_attention=attention, FASTV_image_token_start_index=visual_start,
                     FASTV_image_token_length=visual_count, FASTV_r=1-keep_ratio,
                     seq_length_with_past=attention.shape[-1], device=attention.device)
    exec(compile(ast.fix_missing_locations(ast.Module(body=assignments, type_ignores=[])), str(CORE), 'exec'), namespace)
    return namespace['keep_indexs']


def full_attention(q, k, scale, additive_mask=None):
    logits = torch.matmul(q, k.transpose(-1, -2))*scale
    if additive_mask is not None:
        logits = logits + additive_mask
    return torch.softmax(logits, dim=-1, dtype=torch.float32).to(q.dtype)
