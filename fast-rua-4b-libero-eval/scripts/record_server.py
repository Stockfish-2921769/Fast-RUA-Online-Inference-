"""Runs the LIBERO simulator server unchanged, saving the full MuJoCo state after every control step."""
import os, runpy, sys
import numpy as np
from rua_harness.benches.libero import sim as S
OUT = os.environ["FASTRUA_STATE_OUT"]
rows = []
_reset, _step = S.LiberoSim.reset, S.LiberoSim.step
def snap(self):
    d = self.rs.sim.data._data
    rows.append(np.concatenate([d.qpos, d.qvel]).copy())
def save(self):
    np.savez_compressed(OUT, states=np.array(rows), nq=self.rs.sim.model._model.nq, task=self.task, success=self.success)
def reset(self, seed):
    r = _reset(self, seed); rows.clear(); snap(self); return r
def step(self, action):
    before = self.steps; alive = _step(self, action)
    if self.steps > before:
        snap(self)
        if not alive: save(self)
    return alive
S.LiberoSim.reset, S.LiberoSim.step = reset, step
sys.argv = sys.argv[1:]
runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=False)
