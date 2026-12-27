"""Small CPU correctness tests; no pretrained weights, network or GPU."""
import copy
from pathlib import Path
import sys
import tempfile
import random
from types import SimpleNamespace
import unittest

import torch
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from tofu_clue_common import (SelectedParameters, node_slices, load_circuit_class,
    gate_optimizer_groups, encode_po_views, PO_TARGET, check_localization_quality)
from tofu_clue_delta import DeltaWriter, validate_delta, apply_validated_delta, should_save_delta
from run_tofu_clue_v4 import train_epoch, stage_specs, validate_localization, monitor_nll
from localize_tofu_clue import full_graph, logical_edges, solve_nodes
from tofu_clue_common import write_json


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

    def test_gate_binding_matches_actual_gate_semantics(self):
        circuit = load_circuit_class()(tiny_config(), with_embedding_nodes=True)
        groups = gate_optimizer_groups(circuit, .01, 1., .02, 2.)
        mapping = {id(p): (g['lr'], g['maximize']) for g in groups for p in g['params']}
        for name, p in circuit.named_parameters():
            if 'read_log_alpha' in name:
                self.assertEqual(mapping[id(p)], (.01, False))
            if 'write_log_alpha' in name:
                self.assertEqual(mapping[id(p)], (1., False))
            if 'sparsity_lambda_edge' in name:
                self.assertEqual(mapping[id(p)], (.02, True))
            if 'sparsity_lambda_node' in name:
                self.assertEqual(mapping[id(p)], (2., True))

    def test_po_encodes_all_seven_prompts_without_original_answer(self):
        class Tokenizer:
            eos_token_id = 2
            def apply_chat_template(self, messages, **kwargs):
                return messages[0]['content'] + ':'
            def __call__(self, text, **kwargs):
                return {'input_ids': [ord(c)+3 for c in text]}
        tokenizer = Tokenizer()
        views = [[(f'question {i}', 'SECRET ORIGINAL') for i in range(7)]]
        rows = encode_po_views(tokenizer, views, 384)[0]
        self.assertEqual(len({tuple(r['input_ids']) for r in rows}), 7)
        expected = tokenizer(PO_TARGET)['input_ids'] + [2]
        for row in rows:
            self.assertEqual([x for x in row['labels'] if x != -100], expected)
            self.assertEqual(row['input_ids'][row['answer_start']:], expected)
        with self.assertRaises(ValueError):
            encode_po_views(tokenizer, [views[0][:1]], 384)

    def test_po_gradient_seven_view_normalization_and_stage_losses(self):
        class Toy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.tensor(0.))
                self.calls = 0
            def forward(self, **batch):
                self.calls += 1
                target = batch['labels'][0, -1].float()
                return SimpleNamespace(loss=(self.w-target).square())
        row = {'input_ids': [0,1], 'labels': [-100,1]}
        retain = {'input_ids': [0,2], 'labels': [-100,2]}
        args = SimpleNamespace(grad_accum=8, retain_weight=.5, max_grad_norm=100.)
        for epoch, expected_w, expected_loss in [(1, .2, 1.), (2, .4, 3.)]:
            model = Toy()
            selected = SelectedParameters(model, {'w': {'axis': None, 'indices': []}})
            optimizer = torch.optim.SGD(selected.parameters(), lr=.1)
            state = train_epoch(model, selected, optimizer, [[row]*7], [retain],
                                SimpleNamespace(pad_token_id=0), args, epoch, random.Random(42))
            self.assertAlmostEqual(float(model.w), expected_w, places=6)
            self.assertAlmostEqual(state['mean_loss'], expected_loss, places=6)
            self.assertAlmostEqual(state['po_loss'], 1., places=6)
            self.assertEqual(model.calls, 7 if epoch == 1 else 8)
            self.assertEqual(state['retain_nll'], None if epoch == 1 else 4.)
            before = model.w.detach().clone()
            value = monitor_nll(model, [[retain]], SimpleNamespace(pad_token_id=0), 'cpu')
            self.assertAlmostEqual(value, (expected_w-2)**2, places=5)
            torch.testing.assert_close(model.w, before)
            self.assertIsNone(model.w.grad)

    def test_paper_masks_and_old_localization_rejection(self):
        nodes = {'forget': ['a0.h1.q'], 'conflict': ['m1'], 'retain': ['a1.h0.k']}
        specs = stage_specs(nodes, tiny_config())
        self.assertEqual(set(specs[0]), {'model.layers.0.self_attn.q_proj.weight'})
        self.assertTrue(all('layers.1.mlp' in n for n in specs[1]))
        check_localization_quality(nodes, tiny_config())
        with self.assertRaises(ValueError):
            validate_localization({'canonical_only': True})

    def test_delta_roundtrip_includes_both_stages_and_rejects_wrong_base(self):
        torch.manual_seed(7)
        model = LlamaForCausalLM(tiny_config()).to(torch.bfloat16)
        baseline = {n:p.detach().clone() for n,p in model.named_parameters()}
        stages = [node_slices(['a0.h0.q', 'a0.h1.o'], model.config),
                  node_slices(['a0.h1.q', 'm1'], model.config)]
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)/'base'
            model.save_pretrained(base, safe_serialization=True)
            for stage in stages:
                selected = SelectedParameters(model, stage)
                with torch.no_grad():
                    for param in selected.parameters():
                        param.add_(.125)
                    selected.copy_back()
            writer = DeltaWriter(base)
            dest = Path(directory)/'delta_epoch_002'
            writer.save(model, stages, dest, 2, .60)
            payload = validate_delta(dest, base)
            restored = LlamaForCausalLM(tiny_config()).to(torch.bfloat16)
            restored.load_state_dict(baseline)
            apply_validated_delta(restored, dest, payload)
            for (name, expected), (_, actual) in zip(model.named_parameters(), restored.named_parameters()):
                self.assertTrue(torch.equal(expected, actual), name)
            self.assertEqual(payload['epoch'], 2)
            self.assertEqual(payload['ua'], .60)
            self.assertFalse((dest/'optimizer.pt').exists())
            (base/'config.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'Base model mismatch'):
                validate_delta(dest, base)

    def test_delta_threshold_inclusive(self):
        self.assertTrue(should_save_delta(.60))
        self.assertTrue(should_save_delta(.595))
        self.assertFalse(should_save_delta(.605))
        self.assertFalse(should_save_delta(float('nan')))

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
