"""Small CPU correctness tests; no pretrained weights, network or GPU."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest

import torch
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from tofu_clue_common import SelectedParameters, node_slices, load_circuit_class
from localize_tofu_clue import full_graph, logical_edges, solve_nodes
from tofu_unified_runtime import write_json


def tiny_config():
    return LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=24,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=128, rope_theta=500000.,
        rope_scaling={'rope_type':'llama3', 'factor':8., 'low_freq_factor':1.,
                      'high_freq_factor':4., 'original_max_position_embeddings':64},
        attention_dropout=0., use_cache=False)


class ClueTests(unittest.TestCase):
    def test_full_graph_matches_hf_and_gates_backpropagate(self):
        torch.manual_seed(42)
        config = tiny_config()
        config._attn_implementation = 'eager'
        reference = LlamaForCausalLM(config).eval()
        circuit = load_circuit_class()(copy.deepcopy(config), with_embedding_nodes=True)
        missing, unexpected = circuit.load_state_dict(reference.state_dict(), strict=False)
        self.assertFalse(unexpected)
        self.assertTrue(all('log_alpha' in n or 'sparsity_lambda' in n or n.endswith('_common_mask') or n == 'model.token_write_mask' for n in missing))
        ids = torch.tensor([[1,3,5,7,9]])
        with full_graph(circuit):
            actual = circuit(ids).logits
            writer = circuit(ids.flip(1), output_writer_states=True).writer_states
        torch.testing.assert_close(actual, reference(ids).logits, atol=2e-5, rtol=2e-4)
        for name, p in circuit.named_parameters():
            p.requires_grad_('log_alpha' in name or 'sparsity_lambda' in name)
            if 'log_alpha' in name:
                p.data.zero_()
        circuit.train()
        circuit.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        result = circuit(ids, corr_x=writer, target_edge_sparsity=.5, target_node_sparsity=.5)
        (result.logits.square().mean()+result.edge_loss+result.node_loss).backward()
        grads = [p.grad for n,p in circuit.named_parameters() if 'log_alpha' in n]
        self.assertTrue(any(g is not None and g.abs().sum() > 0 for g in grads))
        self.assertTrue(all(g is None or torch.isfinite(g).all() for g in grads))

    def test_adamw_updates_only_native_head_slices(self):
        model = LlamaForCausalLM(tiny_config())
        before = {n:p.detach().clone() for n,p in model.named_parameters()}
        specs = node_slices(['a0.h1.o', 'a1.h1.k'], model.config)
        selected = SelectedParameters(model, specs)
        optimizer = torch.optim.AdamW(selected.parameters(), lr=.01, weight_decay=.1)
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            for p, _, _, _ in selected.entries:
                p.grad = torch.ones_like(p)
            selected.collect_gradients()
            optimizer.step()
            selected.copy_back()
        for name, p in model.named_parameters():
            changed = p != before[name]
            if name not in specs:
                self.assertFalse(changed.any(), name)
            else:
                expected = torch.zeros_like(changed)
                spec = specs[name]
                expected.index_fill_(spec['axis'], torch.tensor(spec['indices']), True)
                self.assertTrue(torch.equal(changed, expected), name)

    def test_native_kv_indices_and_mlp(self):
        masks = node_slices(['m1', 'a0.h1.k'], tiny_config())
        self.assertEqual(len(masks), 4)
        self.assertEqual(masks['model.layers.0.self_attn.k_proj.weight']['indices'], [4,5,6,7])
        with self.assertRaises(ValueError):
            node_slices(['a0.h2.k'], tiny_config())

    def test_upstream_logical_and_conflict_integration(self):
        a = [('embeds','m0'), ('m0','resid_post')]
        edges = logical_edges(a,a)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            write_json(output/'forget_edges/logical.json', edges)
            write_json(output/'retain_edges/logical.json', edges)
            nodes = solve_nodes(output)
            self.assertIn('m0', set(nodes['forget']+nodes['conflict']+nodes['retain']))
            self.assertFalse(set(nodes['forget']) & set(nodes['conflict']))


if __name__ == '__main__':
    unittest.main()
