"""Extract the final target (destination) phrase from a LIBERO instruction.

pick-and-place  -> the place destination   ("put the bowl on the plate" -> "the plate")
relative place  -> a region                ("... to the right of the plate" -> "the empty area to the right of the plate")
no place verb   -> the manipulated object  ("turn on the stove" -> "the stove")
Tasks with two placements return two targets, in order.
"""
import re

# a new clause starts at "and <verb>"
CLAUSE_SPLIT = re.compile(r"\s+and\s+(?=(?:put|place|pick|open|close|turn|push)\b)")
PLACE_VERB = re.compile(r"^(?:put|place|push)\b")
# destination prepositions, longest first; "it"/"inside" handled separately
DEST = re.compile(
    r"\b(?P<prep>to the front of|to the right of|to the left of|on the top of|on top of|"
    r"into|onto|in|on|inside)\b(?P<rest>.*)$")
RELATIVE = {"to the front of": "the empty area in front of",
            "to the right of": "the empty area to the right of",
            "to the left of": "the empty area to the left of"}


def _object_of(clause):
    """'turn on the stove' -> 'the stove', 'open the middle layer of the drawer' -> same layer."""
    clause = re.sub(r"^(?:turn on|turn off|open|close|pick up|pick)\s+", "", clause)
    return clause.strip()


def parse_targets(instruction, robot_frame=False):
    """robot_frame=True swaps left/right: LIBERO wording is from the robot's view, which faces
    the agentview camera, so the robot's left is the image's right."""
    text = instruction.strip().lower().rstrip(".")
    if robot_frame:
        text = re.sub(r"\b(left|right)\b", lambda m: {"left": "right", "right": "left"}[m.group(1)],
                      text)
    clauses = CLAUSE_SPLIT.split(text)
    targets = []
    for i, clause in enumerate(clauses):
        if not PLACE_VERB.match(clause):
            continue
        # skip "place it" pronoun object, then find the destination prep after the object
        body = re.sub(r"^(?:put|place|push)\s+(?:it\s+)?", "", clause)
        # the moved object can't contain the destination, so search from the last prep
        m = None
        for m in DEST.finditer(body):
            pass
        if m is None:
            continue
        prep, rest = m.group("prep"), m.group("rest").strip()
        if prep == "inside" or rest in ("", "it"):
            # "put the bowl inside" / "put the moka pot on it" -> previous clause's object
            prev = clauses[i - 1] if i > 0 else ""
            targets.append(_object_of(prev) or rest)
        elif prep in RELATIVE:
            targets.append(f"{RELATIVE[prep]} {rest}")
        elif prep in ("on the top of", "on top of"):
            targets.append(f"the top of {rest}")
        else:
            targets.append(rest)
    if not targets:  # no placement: point at the object being manipulated
        targets.append(_object_of(clauses[0]))
    return targets


if __name__ == "__main__":
    import sys
    for line in sys.stdin:
        if line.strip():
            print(f"{line.strip():<95} -> {parse_targets(line)}")
