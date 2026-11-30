"""Trainer modules for DiPA-WM."""

from .baselines import BaselineDsrlTrainer, BaselineFpoTrainer, run_baseline_dsrl, run_baseline_fpo
from .gaussian_direct_pg import run_gaussian_direct_pg
from .gaussian_direct_sac import run_gaussian_direct_sac
from .stage0 import Stage0Trainer
from .diffusion_pretrain import run_diffusion_pretraining
from .stage0_pretrain import run_stage0
from .stage0_warmstart import run_stage0_warmstart
from .stage1 import Stage1Trainer
from .stage1_init import Stage1Initialization, initialize_stage1_components
from .stage1_loop import run_stage1
from .stage2_dsrl import Stage2DsrlTrainer
from .stage2_dsrl_loop import run_stage2_dsrl
from .stage2_fpo import Stage2FpoTrainer
from .stage2_fpo_loop import run_stage2_fpo
from .stage2_init import Stage2Initialization, initialize_stage2_components

__all__ = [
    "BaselineDsrlTrainer",
    "BaselineFpoTrainer",
    "Stage0Trainer",
    "Stage1Initialization",
    "Stage1Trainer",
    "Stage2DsrlTrainer",
    "Stage2FpoTrainer",
    "Stage2Initialization",
    "initialize_stage1_components",
    "initialize_stage2_components",
    "run_baseline_dsrl",
    "run_baseline_fpo",
    "run_gaussian_direct_pg",
    "run_gaussian_direct_sac",
    "run_diffusion_pretraining",
    "run_stage0",
    "run_stage0_warmstart",
    "run_stage1",
    "run_stage2_dsrl",
    "run_stage2_fpo",
]
