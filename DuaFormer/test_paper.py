"""CPU tests using synthetic inputs. Run from the DuaFormer directory."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import paper
from experiments.exp_basic import Exp_Basic


class Benchmark(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(2021)

    def test_model_registration(self):
        class TestExperiment(Exp_Basic):
            def _build_model(self):
                return self.model_dict["DuaFormer"].Model(self.args)
        args = SimpleNamespace(**paper.SETTINGS["Exchange"], use_gpu=False, pred_len=96)
        self.assertIsInstance(TestExperiment(args).model, paper.DuaFormer.Model)

    @torch.no_grad()
    def test_forecasts(self):
        for name, settings in paper.SETTINGS.items():
            for h in paper.HORIZONS:
                with self.subTest(dataset=name, horizon=h):
                    cfg = SimpleNamespace(**settings, pred_len=h)
                    self.assertIn(str(h), cfg.penalty)
                    net = paper.network(cfg, "cpu").eval()
                    y = net(torch.randn(1, 96, cfg.enc_in), None, None, None)
                    self.assertEqual(tuple(y.shape), (1, h, cfg.enc_in))
                    self.assertTrue(torch.isfinite(y).all().item())

    def test_boundaries(self):
        cfg = SimpleNamespace(pred_len=96, batch_size=32)
        x = torch.arange(2000).view(-1, 1)
        train, valid, test, batches = paper.windows((x, 1400, 1600), cfg)
        self.assertEqual([train[-1].item()+95, valid[0].item(), valid[-1].item()+95,
                          test[0].item(), test[-1].item()+95], [1399, 1400, 1599, 1600, 1999])
        xx, yy = next(batches(test))
        self.assertEqual((xx[0, -1, 0].item(), yy[0, 0, 0].item()), (1599, 1600))

    def test_training_and_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            cfg = SimpleNamespace(**paper.SETTINGS["Weather"], dataset="Weather", seed=2022, pred_len=96)
            cfg.epochs, cfg.batch_size, cfg.d_model, cfg.d_ff = 1, 64, 32, 32
            series = paper.dataset(path, cfg, "cpu", smoke=True)
            result = paper.run(cfg, series, path, smoke=True)
            model = paper.network(cfg, "cpu")
            model.load_state_dict(torch.load(next(path.glob("*.pt")), map_location="cpu", weights_only=True))
            _, _, test, batches = paper.windows(series, cfg)
            mse, mae = paper.evaluate(model, batches(test))
            self.assertAlmostEqual(mse, result["mse"])
            self.assertAlmostEqual(mae, result["mae"])


if __name__ == "__main__":
    unittest.main()
