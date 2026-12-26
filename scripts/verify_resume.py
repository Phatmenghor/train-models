"""Run an interrupted two-step CPU LoRA smoke test without registering the result."""
import json
from pathlib import Path
import torch
from shadow.training import adapters, trainer
from shadow.training.config import TrainConfig


class Interrupted(Exception):
    pass


class Probe:
    interrupt = True
    resumed = False

    def check(self):
        pass

    def progress(self, fraction, stage, message):
        print(message)
        if self.interrupt and stage == "train":
            self.interrupt = False
            raise Interrupted()

    def log(self, msg, *args):
        print(msg)
        if "Resumed at step 1 " in msg:
            self.resumed = True


def main():
    torch.set_num_threads(3)
    cfg = TrainConfig(name="recovery-lora", method="lora", device="cpu",
                      base_model="mt-m2m100-418m-base", dataset="smoke-zh-km/v1",
                      batch_size=1, max_steps=2, save_steps=1, eval_samples=1,
                      metric="loss", max_target_length=32, keep_checkpoints=3)
    run = trainer.run_directory(cfg)
    if run.exists():
        raise FileExistsError(run)
    probe = Probe()
    try:
        trainer.train(cfg, probe, run)
    except Interrupted:
        pass
    before = trainer.load_latest(run)
    assert before["position"]["step"] == 1 and before["optimizer"]["state"]
    report = trainer.train(cfg, probe, run)
    after = trainer.load_latest(run)
    changed = sum(not torch.equal(value, after["model"][key]) for key, value in before["model"].items())
    assert probe.resumed and changed and after["position"]["step"] == 2
    assert after["scheduler"]["_last_lr"] != before["scheduler"]["_last_lr"]
    folder = Path(report["model_folder"])
    model = adapters.load_model(folder).eval()
    sample = adapters.Seq2Seq(folder).translate(model, ["你好。"], max_length=32)
    assert sample[0].strip()
    result = dict(verified=True, detail="CPU LoRA • 2 steps • resumed at 1 • export reloaded",
                  changed_tensors=changed, sample=sample, report=report,
                  history=[json.loads(s) for s in (run / "metrics.jsonl").read_text().splitlines()])
    Path("reports/recovery/training.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
