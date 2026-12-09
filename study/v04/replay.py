"""Run one native Rust resident per four-world mission. Python supplies observations and scores actions."""
from contextlib import contextmanager
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "reference/python/v4.0.0"))
from cross_substrate_switcher import CAMPAIGN_BENCHMARKS
import physics_locomotion_sim as physics
import sphere_avatar_world as sphere
import topological_navigation_sim as graph
import worldview_manta_sim as ocean


@contextmanager
def resident(binary, *args):
    with subprocess.Popen([binary, *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        def request(*fields):
            print(*fields, file=proc.stdin, flush=True)
            reply = proc.stdout.readline().split()
            if not reply:
                raise RuntimeError("Missing Rust decision")
            return reply
        try:
            yield request
        finally:
            proc.stdin.close()
            if proc.wait(timeout=10):
                raise RuntimeError("Resident exited with an error")


def navigate(ask, domain, seed):
    world = graph.FractalTopologyWorld(domain)
    obs = world.reset(seed)
    slips = 0
    distress = False
    while True:
        edges = obs.affordances
        fields = (x for edge in edges for x in (edge.edge_id, edge.target_id, edge.local_scent))
        reply = ask("graph", obs.node_id, str(distress).lower(), len(edges), *fields)
        assert reply[0] == "take" and int(reply[1]) in {edge.edge_id for edge in edges}
        obs, _, done, tel = world.step(int(reply[1]))
        slips += tel.slip_ratio >= 0.8
        distress = tel.stability_violation
        if done:
            assert ask("leave", slips/obs.step_count) == ["logged", "Navigator"]
            return int(tel.goal_reached), obs.step_count


def room_kind(kind, philosophy):
    return "chat_room:philosophy" if kind == "chat_room" and philosophy else kind


def visit_rooms(ask, domain, seed):
    world = sphere.KinematicAvatarWorld(domain)
    obs = world.reset(seed)
    violations = shared = 0
    while True:
        room, msg = obs.current_room, obs.incoming_message
        lanes = [(i, room_kind(kind, name == "Philosophy_Chat")) for i,name,kind,_,opened in obs.connected_lanes if opened]
        pending = obs.pending_objectives
        reply = ask("room", room.room_id, room_kind(room.kind,room.topic == "philosophy"),
                    *msg.visual.projected_rgb, msg.visual.spin_hz, msg.audio.tempo_bpm,
                    str(bool(obs.carried_insights)).lower(), len(pending), *pending, len(lanes),
                    *(item for lane in lanes for item in lane))
        if reply[0] == "take":
            target = int(reply[1])
            assert target in {i for i,_ in lanes}
            action = sphere.WorldAction("ROLL_LANE", target, ((0.5,0.5,0.5),)*4, ("STILL",)*4,
                      0,0,0,0.1,0.5, sphere.AudioPacket(0,"SILENT",0), sphere.TextPacket(room.topic,"listen",()))
        else:
            assert reply[0] == "express"
            rgb = tuple(map(float,reply[1:4]))
            spin,tempo = map(float,reply[4:6])
            intent = reply[6]
            audio = sphere.AudioPacket(tempo, msg.audio.key_signature if intent == "compose" else "SILENT",
                                       0.8 if intent == "compose" else 0.05)
            tokens = (room.topic, *obs.carried_insights) if intent == "share_insight" else (room.topic,)
            action = sphere.WorldAction("ENGAGE_ROOM", room.room_id, (rgb,)*4, (msg.visual.dominant_pattern,)*4,
                      0,0,0,spin,0.95,audio,sphere.TextPacket(room.topic,intent,tokens))
        obs, _, done, tel = world.step(action)
        violations += tel.stability_violation
        if action.text_out.intent == "share_insight" and room.topic == "philosophy" and tel.objective_completed:
            shared += 1
        if done:
            assert ask("leave", violations/obs.step_count) == ["logged", "Sphere"]
            return len(world.completed_objectives), len(world.required_objectives), shared


def survey(ask, domain, seed):
    world = ocean.AbyssalOceanWorld(domain)
    obs = world.reset(seed)
    collisions = 0
    while True:
        pings = obs.sonar_pings
        fields = (x for (px,py),kind,hint in pings for x in (px,py,hint,str(kind == ocean.CELL_REEF).lower()))
        reply = ask("ocean", *obs.pos, len(pings), *fields)
        if reply[0] == "glide":
            dx,dy = map(int,reply[1:])
            assert abs(dx) + abs(dy) == 1
            action = ocean.MantaAction("GLIDE",(dx,dy))
        else:
            action = ocean.MantaAction({"probe":"CURIOSITY_PROBE","wait":"SONAR_PING"}[reply[0]],(0,0))
        obs, _, done, tel = world.step(action)
        collisions += tel.collision
        if done:
            assert ask("leave", collisions/obs.step_count) == ["logged", "Manta"]
            return obs.discoveries_found, obs.discoveries_total


def walk(ask, domain, seed):
    world = physics.PlanarQuadrupedPhysicsEngine()
    obs = world.reset(domain, seed)
    for _ in range(round(6.0 / world.dt)):
        reply = ask("legs", obs.sim_time, obs.torso_pitch, obs.pitch_rate, max(obs.foot_slips))
        assert reply[0] == "joints" and len(reply) == 9
        joints = tuple(map(float, reply[1:]))
        obs, _, fallen = world.step(physics.ActuatorCommand(joints[:4], joints[4:]))
        if fallen:
            break
    assert ask("leave", int(fallen)) == ["logged", "Quadruped"]
    return f"{obs.x:.4f}", int(fallen), int(not fallen and obs.x >= 2.5)


def main(binary):
    print("seed\tcampaign\tgraph_goal\tgraph_steps\troom_goals\troom_total\tinsight_shared\tocean_finds\tocean_total\tmeters\tfell\twalk_pass")
    for seed in (7,19,36,42,99):
        for index, campaign in enumerate(CAMPAIGN_BENCHMARKS):
            start = seed * 1000 + index * 100 + 53
            with resident(binary) as ask:
                a = navigate(ask, campaign.topo_domain, start)
                b = visit_rooms(ask, campaign.sphere_domain, start + 1)
                c = survey(ask, campaign.abyss_domain, start + 2)
                d = walk(ask, campaign.physics_domain, start + 3)
            print(seed, campaign.name, *a, *b, *c, *d, sep="\t", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
