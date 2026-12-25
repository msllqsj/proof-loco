"""Load an unexported PROOF checkpoint without initializing an Isaac Lab scene."""

from pathlib import Path
import sys

import torch
from tensordict import TensorDict
import yaml

from observations import LAST_INDICES, PROP_SIZE
from robot import ROOT

# The active environment may have another proof-loco worktree installed in editable mode.
sys.path.insert(0, str(ROOT / "source/z_rl_proof"))
from proof_rl.models import (  # noqa: E402
    ProofGateGruStudentVisionModel,
    ProofGateRssmStudentVisionModel,
    ProofMaskedTeacherEncoderModel,
)

RUNS = {"teacher": "parkour_proof_heightmap", "student": "parkour_proof_vision_distill"}
STUDENTS = {
    "ProofGateStudentVisionModel": ProofGateGruStudentVisionModel,  # Before the GRU/RSSM split.
    "ProofGateGruStudentVisionModel": ProofGateGruStudentVisionModel,
    "ProofGateRssmStudentVisionModel": ProofGateRssmStudentVisionModel,
}


def latest_checkpoint(policy):
    directory = ROOT / "logs/z_rl" / RUNS[policy]
    # Run directories have sortable timestamp prefixes. Ignore runs with no saved model.
    files = [p for p in directory.glob("*/model_*.pt") if p.stem[6:].isdigit()]
    if not files:
        raise FileNotFoundError(f"No checkpoints in {directory}. Supply --checkpoint PATH.")
    return max(files, key=lambda p: (p.parent.name, int(p.stem[6:])))


class AgentLoader(yaml.SafeLoader):
    """The training config emits Python tuples for ranges."""


AgentLoader.add_constructor("tag:yaml.org,2002:python/tuple", AgentLoader.construct_sequence)


class Policy:
    def __init__(self, kind, checkpoint=None):
        path = Path(checkpoint).expanduser().resolve() if checkpoint else latest_checkpoint(kind)
        print(f"[{kind}] {path}", flush=True)
        config_path = path.parent / "params/agent.yaml"
        if not config_path.is_file():
            raise FileNotFoundError(f"Keep the training run's params/agent.yaml next to the checkpoint: {config_path}")
        config = yaml.load(config_path.read_text(), Loader=AgentLoader)
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.student = kind == "student"
        key = "student" if self.student else ("actor" if "actor_state_dict" in state else "teacher")
        if f"{key}_state_dict" not in state or key not in config:
            raise ValueError(f"{path.name} does not contain a PROOF {kind} policy")
        args = config[key].copy()
        name = args.pop("class_name").split(":")[-1]
        if config.get("obs_group_concat_mode", "term_major") != "term_major":
            raise ValueError("Sim2Sim requires term_major observations")
        if self.student:
            if name not in STUDENTS:
                raise ValueError(f"Unsupported PROOF student: {name}")
            cls = STUDENTS[name]
            args["latent_spec"]["class_name"] = cls.latent_spec_class
        else:
            cls = ProofMaskedTeacherEncoderModel
            if name != cls.__name__:
                raise ValueError(f"Expected {cls.__name__}, got {name}")
        args.pop("init_weights", None)
        self.sensor = "depth_image" if self.student else "heightmap"
        tensors = {"prop": torch.zeros(1, PROP_SIZE),
                   self.sensor: torch.zeros(1, 2, 23, 44) if self.student else torch.zeros(1, 162)}
        if not self.student:
            tensors[args["mask_obs_group"]] = torch.ones(1, 1)
        self.obs = TensorDict(tensors, batch_size=[1])
        self.net = cls(self.obs, config["obs_groups"], key, 12,
                       obs_group_time_slice_map={"prop": {"last": torch.from_numpy(LAST_INDICES)}}, **args)
        self.net.load_state_dict(state[f"{key}_state_dict"], strict=True)
        self.net.eval()

    def reset(self):
        if self.student:
            self.net.reset()
            self.gate = None

    @torch.inference_mode()
    def act(self, prop, sensor):
        self.obs["prop"][0].copy_(torch.from_numpy(prop))
        self.obs[self.sensor][0].copy_(torch.from_numpy(sensor))
        action, context = self.net.forward_with_context(self.obs)
        if self.student:
            self.gate = context["raw_gate"].item(), bool(context["gate"].item())
        return action[0].numpy()
