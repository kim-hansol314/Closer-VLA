"""
Manual editor for the magnify target boxes (tkinter, run on a machine with a display).

Starts from the MolmoPoint boxes and saves corrections to a separate file, so the MolmoPoint results are kept:
    train   <annot_dir>/<suite>/manual_points.json         keyed by episode key
    eval    <eval_dir>/manual_points.json                 keyed by "suite/task_id/episode"
The labels step (annotate_molmo_targets.py labels) and the eval merge (precompute_eval_targets.py merge) read them.

    python scripts/data/box_editor.py --suite libero_90
    python scripts/data/box_editor.py --suite libero_90 --filter cabinet
    python scripts/data/box_editor.py --suite libero_90 --per_instruction   # one frame per instruction
    python scripts/data/box_editor.py --eval --suite libero_10

Keys
    Left / Right     previous / next frame (unconfirmed edits stay in memory)
    Enter            confirm and save this frame, go to the next one
                     (--per_instruction: also copies the boxes to every unconfirmed episode of the instruction)
    mouse drag       move the active box (click inside another target's box to select it)
    wheel            resize the active box
    Tab              next target (multi-target tasks)
    Delete           no box for the active target (the episode is then trained with the crop off)
    r                reset to MolmoPoint
    a                copy the boxes to every unconfirmed episode of the same instruction
    n                jump to the next unconfirmed frame
    q / Escape       quit (confirmed frames are already saved)
    click in list    jump to a frame, or to the first unsaved frame of a task

The list on the left shows tasks (instructions) and their episodes, colored by state:
    green   saved      confirmed or copied
    orange  not saved  opened or edited, but not confirmed; a task is orange until every episode is saved
    gray    unopened
Opened frames are remembered across runs in opened_frames.json next to manual_points.json.
"""

import argparse
import json
import os
import pickle
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from PIL import Image, ImageTk

BOX = 0.2  # default box size (fraction of the image side), as in the MolmoPoint labels
MARGIN, MIN_CROP = 0.25, 0.2  # crop_to_bboxes defaults: the window the model actually sees
VIEW, PREVIEW = 672, 336
COLORS = ["#ff3030", "#2a8cff", "#30d050"]
LIST_WIDTH = 400
# state -> (list marker, text color, background); the marker keeps the state readable on the selected row
STATES = {
    "saved": ("\u25cf", "#0b6b2b", "#d9f2df"),
    "unsaved": ("\u25d0", "#9a4a00", "#ffe6c7"),
    "unopened": ("\u25cb", "#707070", "#ffffff"),
}


def crop_window(cx, cy, size):
    """same window as src/model/vla/processing.crop_to_bboxes (normalized)"""
    side = min(max(size * (1 + 2 * MARGIN), MIN_CROP), 1.0)
    cx = min(max(cx, side / 2), 1 - side / 2)
    cy = min(max(cy, side / 2), 1 - side / 2)
    return cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2


def load_items(args):
    """-> items [{id, image, instruction, targets, points}], manual file path"""
    if args.eval:
        idx = json.load(open(Path(args.eval_dir) / "index.json"))["frames"]
        molmo = json.load(open(args.eval_targets))["episodes"]
        items = []
        for r in idx:
            if args.suite and r["suite"] != args.suite:
                continue
            k = f"{r['suite']}/{r['task_id']}/{r['episode']}"
            m = molmo.get(k, {})
            items.append({"id": k, "image": r["file"], "instruction": r["instruction"],
                          "targets": m.get("targets") or [], "points": m.get("points") or []})
        return items, Path(args.eval_dir) / "manual_points.json"
    d = Path(args.annot_dir) / args.suite
    eps = pickle.load(open(d / "episodes.pkl", "rb"))
    pts = json.load(open(d / "points.json"))
    items = []
    for e in eps:
        p = pts.get(e["key"], {})
        items.append({"id": e["key"], "image": str(d / "frames" / f"{e['key']}.png"), "instruction": e["instruction"],
                      "targets": p.get("targets") or [], "points": p.get("points") or []})
    items.sort(key=lambda it: it["instruction"])  # stable: episodes of one task stay in dataset order
    return items, d / "manual_points.json"


class Editor:
    def __init__(self, root, items, manual_path, per_instruction, start=0):
        self.root, self.all_items, self.path, self.per_instruction = root, items, manual_path, per_instruction
        self.manual = json.load(open(manual_path)) if manual_path.exists() else {}
        self.pending = {}  # id -> boxes edited but not confirmed
        if per_instruction:
            seen, view = set(), []
            for it in items:
                if it["instruction"] not in seen:
                    seen.add(it["instruction"])
                    view.append(it)
            self.items = view
        else:
            self.items = items
        self.i, self.active, self.drag = min(start, len(self.items) - 1), 0, False
        self.opened_path = manual_path.with_name("opened_frames.json")
        self.opened = set(json.load(open(self.opened_path))) if self.opened_path.exists() else set()

        root.title("Closer-VLA box editor")
        self.status = tk.Label(root, anchor="w", font=("TkDefaultFont", 11))
        self.status.pack(side=tk.BOTTOM, fill=tk.X, padx=6, pady=4)
        top = tk.Frame(root)
        top.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.build_list(top)
        self.canvas = tk.Canvas(top, width=VIEW, height=VIEW, highlightthickness=0, cursor="crosshair")
        self.canvas.pack(side=tk.LEFT, anchor="n")
        right = tk.Frame(top)
        right.pack(side=tk.LEFT, anchor="n", padx=8)
        tk.Label(right, text="crop the model sees (active target)").pack(anchor="w")
        self.preview = tk.Label(right, width=PREVIEW, height=PREVIEW, bg="black")
        self.preview.pack()
        self.info = tk.Label(right, justify=tk.LEFT, anchor="w", wraplength=PREVIEW, font=("TkDefaultFont", 11))
        self.info.pack(anchor="w", pady=6, fill=tk.X)
        tk.Label(right, justify=tk.LEFT, anchor="w", fg="#666", text=(
            "<- ->  move   Enter  confirm+next\n"
            "drag  move box   wheel  resize\n"
            "Tab  target   Del  no box   r  reset\n"
            "a  copy to task   n  next unconfirmed   q  quit")).pack(anchor="w")

        root.bind("<Left>", lambda e: self.go(-1))
        root.bind("<Right>", lambda e: self.go(1))
        root.bind("<Return>", lambda e: self.confirm())
        root.bind("<KP_Enter>", lambda e: self.confirm())
        root.bind("<Tab>", self.next_target)
        root.bind("<Delete>", lambda e: self.toggle_none())
        root.bind("r", lambda e: self.reset())
        root.bind("a", lambda e: self.copy_to_task())
        root.bind("n", lambda e: self.next_unconfirmed())
        root.bind("q", lambda e: root.destroy())
        root.bind("<Escape>", lambda e: root.destroy())
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", lambda e: setattr(self, "drag", False))
        self.canvas.bind("<Button-4>", lambda e: self.resize(+0.02))  # X11 wheel
        self.canvas.bind("<Button-5>", lambda e: self.resize(-0.02))
        self.canvas.bind("<MouseWheel>", lambda e: self.resize(0.02 if e.delta > 0 else -0.02))
        self.load()

    # ---------- task list ----------#

    def build_list(self, parent):
        frame = tk.Frame(parent, width=LIST_WIDTH)
        frame.pack_propagate(False)  # keep the width although the list column is wider
        frame.pack(side=tk.LEFT, fill=tk.Y, padx=(6, 8))
        legend = tk.Frame(frame)
        legend.pack(side=tk.TOP, anchor="w", pady=2)
        self.legend = {}
        for state in STATES:
            _, fg, bg = STATES[state]
            self.legend[state] = tk.Label(legend, fg=fg, bg=bg, padx=6, pady=1)
            self.legend[state].pack(side=tk.LEFT, padx=(0, 4))

        self.tree = ttk.Treeview(frame, show="tree", selectmode="browse", takefocus=0)
        # wider than the visible area, so long instructions can be scrolled into view
        self.tree.column("#0", width=LIST_WIDTH, minwidth=LIST_WIDTH * 2, stretch=True)
        yscroll = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=self.tree.yview)
        xscroll = ttk.Scrollbar(frame, orient=tk.HORIZONTAL, command=self.tree.xview)
        self.tree.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)
        xscroll.pack(side=tk.BOTTOM, fill=tk.X)
        yscroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        for state, (_, fg, bg) in STATES.items():
            self.tree.tag_configure(state, foreground=fg, background=bg)

        self.pos = {it["id"]: k for k, it in enumerate(self.items)}  # frames that can be shown
        self.tasks, self.task_row = {}, {}  # instruction -> episodes / row
        for it in self.all_items:
            self.tasks.setdefault(it["instruction"], []).append(it)
        self.row_item, self.item_row, self.row_state, self.open_row, self.row_shown = {}, {}, {}, None, None
        for instruction, eps in self.tasks.items():
            row = self.task_row[instruction] = self.tree.insert("", "end")
            if not self.per_instruction:
                for n, it in enumerate(eps):
                    r = self.item_row[it["id"]] = self.tree.insert(row, "end")
                    self.row_item[r] = (n, it)
            self.refresh_task(instruction)
        # the list only reacts to the mouse; keys always go to the editor
        self.tree.bindtags((str(self.tree), "Treeview", "all"))
        self.tree.bind("<ButtonRelease-1>", self.on_list_click)

    def state(self, it):
        if it["id"] in self.pending:
            return "unsaved"
        if it["id"] in self.manual:
            return "saved"
        return "unsaved" if it["id"] in self.opened else "unopened"

    def set_row(self, row, state, text):
        if self.row_state.get(row) != (state, text):
            self.row_state[row] = (state, text)
            self.tree.item(row, text=f"{STATES[state][0]} {text}", tags=(state,))

    def refresh_item(self, it):
        row = self.item_row.get(it["id"])
        if row is not None:
            copied = "" if self.manual.get(it["id"], {}).get("status") != "copied" else "  (copied)"
            edited = "  (edited)" if it["id"] in self.pending else ""
            self.set_row(row, self.state(it), f"{self.row_item[row][0] + 1}{edited or copied}")

    def refresh_task(self, instruction, items=None):
        """update the task row and the given episodes (default: all of them)"""
        eps = self.tasks[instruction]
        for it in eps if items is None else items:
            self.refresh_item(it)
        states = [self.state(it) for it in eps]
        n = states.count("saved")
        state = "saved" if n == len(eps) else "unopened" if states.count("unopened") == len(eps) else "unsaved"
        self.set_row(self.task_row[instruction], state, f"[{n}/{len(eps)}] {instruction}")
        if len(self.task_row) == len(self.tasks):  # not while the list is being filled
            self.update_legend()

    def update_legend(self):
        counts = dict.fromkeys(STATES, 0)
        for it in self.all_items:
            counts[self.state(it)] += 1
        for state, label in self.legend.items():
            name = {"saved": "saved", "unsaved": "not saved", "unopened": "unopened"}[state]
            label.config(text=f"{STATES[state][0]} {name} {counts[state]}")

    def show_in_list(self):
        task = self.task_row[self.item["instruction"]]
        row = self.item_row.get(self.item["id"], task)
        if self.open_row not in (None, task):
            self.tree.item(self.open_row, open=False)  # keep only the current task unfolded
        self.open_row = task
        self.tree.item(task, open=True)
        self.tree.selection_set(row)
        self.tree.see(row)

    def on_list_click(self, e):
        self.canvas.focus_set()
        row = self.tree.identify_row(e.y)
        if not row or "indicator" in self.tree.identify_element(e.x, e.y):
            return  # the fold arrow only folds
        if row in self.row_item:
            target = self.row_item[row][1]
        else:
            instruction = next(k for k, r in self.task_row.items() if r == row)
            eps = [it for it in self.tasks[instruction] if it["id"] in self.pos]
            if self.item["instruction"] == instruction:
                target = self.item  # already in this task: stay on the current frame
            else:
                target = next((it for it in eps if self.state(it) != "saved"), eps[0])
        if target is not self.item:
            self.i, self.active = self.pos[target["id"]], 0
            self.load()
        else:
            self.show_in_list()

    # ---------- state ----------#

    @property
    def item(self):
        return self.items[self.i]

    def molmo_boxes(self, it):
        n = max(len(it["targets"]), len(it["points"]), 1)
        pts = list(it["points"]) + [None] * (n - len(it["points"]))
        # a target without a MolmoPoint point starts in the image center, marked so it is easy to spot
        return [{"p": list(p) if p else [0.5, 0.5], "size": BOX, "none": False, "missing": p is None} for p in pts]

    def boxes_for(self, it):
        if it["id"] in self.pending:
            return self.pending[it["id"]]
        m = self.manual.get(it["id"])
        if m:
            return [{"p": list(p) if p else [0.5, 0.5], "size": s, "none": p is None, "missing": False}
                    for p, s in zip(m["points"], m["sizes"])]
        return self.molmo_boxes(it)

    def edit(self):
        """boxes of the current item, copied into pending on the first change"""
        it = self.item
        if it["id"] not in self.pending:
            self.pending[it["id"]] = [dict(b, p=list(b["p"])) for b in self.boxes_for(it)]
        return self.pending[it["id"]]

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        json.dump(self.manual, open(tmp, "w"))
        os.replace(tmp, self.path)

    def record(self, it, boxes, status):
        self.manual[it["id"]] = {
            "instruction": it["instruction"], "targets": it["targets"], "status": status,
            "points": [None if b["none"] else [round(b["p"][0], 4), round(b["p"][1], 4)] for b in boxes],
            "sizes": [round(b["size"], 4) for b in boxes]}
        self.pending.pop(it["id"], None)

    # ---------- actions ----------#

    def go(self, step):
        self.i = (self.i + step) % len(self.items)
        self.active = 0
        self.load()

    def confirm(self):
        it, boxes = self.item, self.boxes_for(self.item)
        self.record(it, boxes, "confirmed")
        n = self.copy_to_task(save=False) if self.per_instruction else 0
        self.refresh_task(it["instruction"], [it])
        self.save()
        self.flash(f"saved{f' (+{n} episodes of this task)' if n else ''}")
        self.go(1)

    def copy_to_task(self, save=True):
        boxes = self.boxes_for(self.item)
        n = 0
        for it in self.all_items:
            if it["instruction"] == self.item["instruction"] and it["id"] != self.item["id"] \
                    and self.manual.get(it["id"], {}).get("status") != "confirmed":
                self.record(it, boxes, "copied")
                n += 1
        self.refresh_task(self.item["instruction"])
        if save:
            self.save()
            self.flash(f"copied to {n} unconfirmed episodes of this task")
            self.draw()
        return n

    def next_unconfirmed(self):
        for s in range(1, len(self.items) + 1):
            j = (self.i + s) % len(self.items)
            if self.manual.get(self.items[j]["id"], {}).get("status") != "confirmed":
                self.i, self.active = j, 0
                self.load()
                return
        self.flash("every frame is confirmed")

    def next_target(self, event=None):
        self.active = (self.active + 1) % len(self.boxes_for(self.item))
        self.draw()
        return "break"  # keep Tab from moving the focus

    def toggle_none(self):
        b = self.edit()[self.active]
        b["none"] = not b["none"]
        self.draw()

    def reset(self):
        self.pending[self.item["id"]] = self.molmo_boxes(self.item)
        self.draw()

    def resize(self, d):
        b = self.edit()[self.active]
        b["size"] = min(max(b["size"] + d, 0.06), 0.8)
        self.draw()

    def on_press(self, e):
        x, y = e.x / VIEW, e.y / VIEW
        boxes = self.boxes_for(self.item)
        for k, b in enumerate(boxes):  # clicking inside another target's box selects it
            h = b["size"] / 2
            if k != self.active and not b["none"] and abs(x - b["p"][0]) <= h and abs(y - b["p"][1]) <= h:
                self.active = k
                break
        self.drag = True
        self.on_drag(e)

    def on_drag(self, e):
        if not self.drag:
            return
        b = self.edit()[self.active]
        b["p"] = [min(max(e.x / VIEW, 0.0), 1.0), min(max(e.y / VIEW, 0.0), 1.0)]
        b["none"] = b["missing"] = False
        self.draw()

    # ---------- drawing ----------#

    def flash(self, text):
        self.status.config(text=text, fg="#0a7d2a")
        self.root.after(1500, self.update_status)

    def update_status(self):
        n_conf = sum(m.get("status") == "confirmed" for m in self.manual.values())
        n_copy = sum(m.get("status") == "copied" for m in self.manual.values())
        self.status.config(fg="black", text=f"{self.i + 1} / {len(self.items)}    confirmed {n_conf}, copied {n_copy}"
                                            f"    -> {self.path}")

    def load(self):
        self.img = Image.open(self.item["image"]).convert("RGB")
        self.tk_img = ImageTk.PhotoImage(self.img.resize((VIEW, VIEW), Image.BICUBIC))
        if self.item["id"] not in self.opened:
            self.opened.add(self.item["id"])
            tmp = self.opened_path.with_suffix(".tmp")
            json.dump(sorted(self.opened), open(tmp, "w"))
            os.replace(tmp, self.opened_path)
            self.refresh_task(self.item["instruction"], [self.item])
        self.show_in_list()
        self.draw()

    def draw(self):
        c, it = self.canvas, self.item
        boxes = self.boxes_for(it)
        shown = (it["id"], self.state(it), it["id"] in self.pending)
        if self.row_shown != shown:  # e.g. the first edit of a frame
            self.row_shown = shown
            self.refresh_task(it["instruction"], [it])
        self.active = min(self.active, len(boxes) - 1)
        c.delete("all")
        c.create_image(0, 0, anchor="nw", image=self.tk_img)
        for k, b in enumerate(boxes):
            if b["none"]:
                continue
            col, w = COLORS[k % 3], (3 if k == self.active else 1)
            x, y, h = b["p"][0] * VIEW, b["p"][1] * VIEW, b["size"] / 2 * VIEW
            if k == self.active:  # the window the model actually crops
                wx0, wy0, wx1, wy1 = (v * VIEW for v in crop_window(*b["p"], b["size"]))
                c.create_rectangle(wx0, wy0, wx1, wy1, outline="#ffd400", dash=(6, 4), width=2)
            c.create_rectangle(x - h, y - h, x + h, y + h, outline=col, width=w, dash=(3, 3) if b["missing"] else None)
            c.create_oval(x - 5, y - 5, x + 5, y + 5, fill=col, outline="white", width=2)
            c.create_text(x - h + 4, y - h + 2, anchor="nw", text=str(k + 1), fill=col, font=("TkDefaultFont", 12, "bold"))

        b = boxes[self.active]
        if b["none"]:
            self.preview.config(image="", text="no box (crop off)", fg="white", compound="center")
        else:
            x0, y0, x1, y1 = (round(v * self.img.width) for v in crop_window(*b["p"], b["size"]))
            self.tk_prev = ImageTk.PhotoImage(self.img.crop((x0, y0, x1, y1)).resize((PREVIEW, PREVIEW), Image.BICUBIC))
            self.preview.config(image=self.tk_prev, text="")

        m = self.manual.get(it["id"], {})
        state = "edited (Enter to confirm)" if it["id"] in self.pending else m.get("status", "MolmoPoint")
        tg = "\n".join(f"  {k + 1}. {t}" + ("  [no point]" if bb["missing"] else "") + ("  [no box]" if bb["none"] else "")
                       for k, (t, bb) in enumerate(zip(it["targets"] + [""] * len(boxes), boxes)))
        self.info.config(text=f"{it['instruction']}\n\ntargets (active {self.active + 1}):\n{tg}\n\n"
                              f"size {b['size']:.2f}    state: {state}\n{it['id']}")
        self.update_status()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="libero_90")
    ap.add_argument("--eval", action="store_true", help="edit the evaluation boxes instead of the training ones")
    ap.add_argument("--annot_dir", default="/home/kist/vla_data/annot")
    ap.add_argument("--eval_dir", default="/home/kist/vla_data/eval_frames")
    ap.add_argument("--eval_targets", default="config/target_bbox/eval_molmo.json")
    ap.add_argument("--filter", default=None, help="only instructions containing this text")
    ap.add_argument("--per_instruction", action="store_true", help="one frame per instruction; Enter copies to all")
    ap.add_argument("--start", type=int, default=0)
    args = ap.parse_args()

    items, path = load_items(args)
    if args.filter:
        items = [it for it in items if args.filter.lower() in it["instruction"].lower()]
    if not items:
        raise SystemExit("no frames match")
    root = tk.Tk()
    Editor(root, items, path, args.per_instruction, args.start)
    root.mainloop()


if __name__ == "__main__":
    main()
