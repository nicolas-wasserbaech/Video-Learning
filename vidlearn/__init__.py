"""vidlearn – Lernen von Roboter-Bewegungsabläufen aus unbeschrifteten Videos.

Gymnasium-ID:  gymnasium.make("vidlearn/Tabletop-v0", task="pick_place", control_mode="ee_abs")
"""

from gymnasium.envs.registration import register, registry

if "vidlearn/Tabletop-v0" not in registry:
    register(id="vidlearn/Tabletop-v0", entry_point="vidlearn.sim.env:TabletopEnv")
