"""Render a recorded episode: python render_video.py <states.npz> <episode dir> <out.avi>"""
import glob, json, re, sys
from rua_harness.benches import egl
egl.pin("0")  # same render GPU selection as the evaluation server
import cv2, mujoco, numpy as np
from PIL import Image, ImageDraw, ImageFont
from rua_harness.benches.libero import sim as S
npz, ep, out = sys.argv[1:4]
z = np.load(npz); states = z["states"]; nq = int(z["nq"]); task = str(z["task"])
res = json.load(open(ep + "/result.json")); limit = res["step_limit"]
assert len(states) == res["step"] + 1, (len(states), res["step"])
ends, codes, last = [], [], 0
for l in open(ep + "/cells.jsonl"):
    c = json.loads(l); m = re.findall(r"\[(\d+) steps left\]", c["output"])
    if m: last = limit - int(m[-1])
    ends.append(last); codes.append(c["code"])
ends[-1] = res["step"]
SZ = 720
sim = S.LiberoSim(task, size=SZ); sim.reset(res["seed"])
rs = sim.rs
if rs.sim._render_context_offscreen is None:
    from robosuite.utils.binding_utils import MjRenderContextOffscreen
    print("creating off-screen context")
    MjRenderContextOffscreen(rs.sim, device_id=rs.render_gpu_device_id)
    rs.sim._render_context_offscreen.vopt.geomgroup[0] = 1 if rs.render_collision_mesh else 0
    rs.sim._render_context_offscreen.vopt.geomgroup[1] = 1 if rs.render_visual_mesh else 0
def pose(i):
    sim.data.qpos[:] = states[i][:nq]; sim.data.qvel[:] = states[i][nq:]; mujoco.mj_forward(sim.model, sim.data)
def shot(cam, n=SZ):
    return np.ascontiguousarray(sim.rs.sim.render(width=n, height=n, camera_name=S.P.CAMERAS[cam])[::-1])
for f in sorted(glob.glob(ep + "/frames/*_agentview.jpg")):
    k = int(re.search(r"cell(\d+)", f).group(1)); pose(ends[k - 1])
    a = np.asarray(Image.open(f).convert("RGB")).astype(int); b = shot("agentview", a.shape[0]).astype(int)
    print("check", task, "turn", k, "step", ends[k - 1], "mean abs diff %.2f/255" % np.abs(a - b).mean())
F = "/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf"
big, mid, mono = ImageFont.truetype(F % "-Bold", 23), ImageFont.truetype(F % "", 18), ImageFont.truetype(F % "Mono", 13)
def wrap(d, s, font, w):
    L = [""]
    for x in s.split():
        t = (L[-1] + " " + x).strip()
        if d.textlength(t, font=font) <= w or not L[-1]: L[-1] = t
        else: L.append(x)
    return L
vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"MJPG"), 20, (1280, 720)); vw.set(cv2.VIDEOWRITER_PROP_QUALITY, 95); assert vw.isOpened()
for i in range(len(states)):
    pose(i); im = Image.new("RGB", (1280, 720), (18, 20, 24)); im.paste(Image.fromarray(shot("agentview")), (0, 0))
    im.paste(Image.fromarray(shot("wrist")).resize((330, 330), Image.LANCZOS), (835, 158)); d = ImageDraw.Draw(im)
    y = 16
    for t in wrap(d, res["instruction"][0].upper() + res["instruction"][1:], big, 530)[:3]: d.text((738, y), t, font=big, fill=(255, 255, 255)); y += 29
    turn = next((k for k, e in enumerate(ends) if i <= e), len(ends) - 1)
    d.text((738, 124), "turn %d/%d   step %d (limit %d)" % (turn + 1, len(ends), i, limit), font=mid, fill=(150, 200, 255))
    d.text((738, 498), "Code written by Fast-RUA-4B-SFT:", font=mid, fill=(150, 200, 255))
    lines = codes[turn].split("\n")
    for j, t in enumerate(lines[:12]): d.text((738, 526 + 16 * j), t[:66] + ("…" if len(t) > 66 else ""), font=mono, fill=(205, 210, 215))
    end = i == len(states) - 1
    if end: d.rectangle((14, 14, 196, 54), fill=(28, 140, 70)); d.text((28, 20), "SUCCESS", font=big, fill="white")
    fr = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    for _ in range(40 if end else 1): vw.write(fr)
    if i in (0, len(states) // 2) or end: im.save("%s_%04d.jpg" % (out[:-4], i), quality=88)
vw.release(); print("wrote", out, len(states) + 39, "frames")
