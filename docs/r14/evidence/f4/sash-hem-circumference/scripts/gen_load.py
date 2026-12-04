import sys, numpy as np
sys.path.insert(0,'.')
from tools.phase import s6_garment_derive as S6
GLB='C:/Projects/vrchat-avatar-factory/builds/_vault/generation/meshy/01a15d6f-029e-7704-b008-0ffb38f1f7a6/model.glb'
V,F,UV,tex=S6.load_generation(GLB)
print(V.shape,F.shape,V.min(0),V.max(0),tex.size,tex.mode)
np.savez('C:/Users/developer/AppData/Local/Temp/claude/C--Projects-vrchat-avatar-factory-worktrees-relay-producer-integration/8ef75458-53f6-469a-be5f-6413c8b2ff82/scratchpad/diagH/gen.npz',V=V,F=F,UV=UV)
tex.convert('RGB').save('C:/Users/developer/AppData/Local/Temp/claude/C--Projects-vrchat-avatar-factory-worktrees-relay-producer-integration/8ef75458-53f6-469a-be5f-6413c8b2ff82/scratchpad/diagH/gen_tex.png')
