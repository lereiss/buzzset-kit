#!/usr/bin/env python3
"""
COCO Annotation Review Tool.

Swipe through annotated keyframes from a COCO video dataset, review and edit
bounding boxes, and animate the 5 preceding neighbor frames for temporal context.

Controls:
    A/D or Left/Right: Navigate keyframes
    Y/Shift+Y: Skip forward/backward 10 keyframes
    Q/E: Step through preceding neighbor frames (-5..0)
    F: Flip through all neighbor frames at 30ms each (animation)
    W: Return to keyframe (offset 0)
    Left click: Select box
    Left drag: Draw new bounding box
    Right click: Delete box under cursor
    Delete/Backspace: Delete selected box
    1-4: Change active class ID (only ids present in the JSON's categories)
    C: Change class of selected box to active class
    V: Open Video Navigator (Up/Down to browse, Enter to jump, Esc to close)
    S: Save annotations to JSON (also saves on Escape)
    Escape: Save and quit

Usage:
    buzzset-annotate --ann /path/to/BuzzSet/annotations/valid.json --images /path/to/BuzzSet/videos

Saving writes atomically (temp file + rename); the original file is kept once
as <ann>.bak on the first save of a session.
"""

import argparse
import copy
import json
import os
import cv2
import numpy as np
from pathlib import Path
from typing import List, Optional, Dict, Tuple
from dataclasses import dataclass, field


@dataclass
class BBox:
    x1: int
    y1: int
    x2: int
    y2: int
    class_id: int
    ann_id: Optional[int] = None  # None for newly added boxes
    attributes: Dict = field(default_factory=lambda: {'occluded': 3})
    extra: Dict = field(default_factory=dict)  # other COCO keys, preserved on save


class CocoAnnotationReviewer:
    COLOR_ANN = (0, 255, 0)       # Green - existing annotations
    COLOR_SELECTED = (0, 0, 255)  # Red - selected
    COLOR_DRAWING = (255, 0, 255) # Magenta - drawing preview
    COLOR_NEIGHBOR = (255, 255, 0) # Cyan border when viewing neighbor
    COLOR_UI_BG = (50, 50, 50)
    COLOR_UI_TEXT = (255, 255, 255)

    CLASS_COLORS = {
        1: (0, 165, 255),   # bee - orange
        2: (0, 255, 255),   # bumblebee - yellow
        3: (255, 0, 0),     # hoverfly - blue
        4: (255, 0, 255),   # moth - magenta
    }

    _CORE_KEYS = {'id', 'image_id', 'category_id', 'bbox', 'area', 'iscrowd', 'attributes'}

    def __init__(self, coco_json: str, images_dir: str):
        self.coco_json_path = Path(coco_json)
        self.images_dir = Path(images_dir)
        self._backup_done = False

        with open(self.coco_json_path) as f:
            self.coco = json.load(f)

        self.categories: Dict[int, str] = {
            cat['id']: cat['name'] for cat in self.coco['categories']
        }

        # Build lookup structures
        self._img_by_id: Dict[int, dict] = {img['id']: img for img in self.coco['images']}
        self._img_by_video_frame: Dict[Tuple[int, int], dict] = {
            (img['video_id'], img['frame_index']): img
            for img in self.coco['images']
        }

        # Group annotations by image_id (work on a mutable copy)
        self._anns_by_image: Dict[int, List[dict]] = {}
        for ann in self.coco['annotations']:
            self._anns_by_image.setdefault(ann['image_id'], []).append(ann)

        self._next_ann_id = max((ann['id'] for ann in self.coco['annotations']), default=0) + 1
        self._modified = False

        # Extract keyframes in order
        self.keyframes: List[dict] = sorted(
            [img for img in self.coco['images'] if img.get('is_keyframe')],
            key=lambda x: (x['video_id'], x['frame_index'])
        )
        print(f"Loaded {len(self.keyframes)} keyframes, "
              f"{len(self.coco['annotations'])} annotations, "
              f"{len(self.categories)} categories")

        # Build video list for navigator: (video_id, name, first_kf_idx, kf_count, ann_count)
        self._video_list: List[Tuple[int, str, int, int, int]] = []
        self._build_video_list()

        # Navigator overlay state
        self._nav_mode = False
        self._nav_cursor = 0   # highlighted row in the video list
        self._nav_scroll = 0   # first visible row index

        # State
        self.current_index = 0
        self.current_image: Optional[np.ndarray] = None
        self.current_boxes: List[BBox] = []
        self.selected_idx: Optional[int] = None
        self.current_class_id = min(self.categories) if self.categories else 1
        self.neighbor_offset = 0  # 0 = keyframe, -5..-1 = preceding frames

        # Drawing state
        self.drawing = False
        self.draw_start: Optional[Tuple[int, int]] = None
        self.draw_current: Optional[Tuple[int, int]] = None
        self.drag_threshold = 5

        # Canvas layout
        self.border_thickness = 8
        self.status_bar_height = 30
        self.help_bar_height = 25
        self.img_offset_x = self.border_thickness
        self.img_offset_y = self.border_thickness + self.status_bar_height

    # ------------------------------------------------------------------
    # Video list
    # ------------------------------------------------------------------

    def _build_video_list(self):
        """Precompute per-video stats for the navigator."""
        from collections import defaultdict
        kf_first: Dict[int, int] = {}   # video_id -> first keyframe index in self.keyframes
        kf_count: Dict[int, int] = defaultdict(int)
        ann_count: Dict[int, int] = defaultdict(int)

        for kf_idx, kf in enumerate(self.keyframes):
            vid = kf['video_id']
            if vid not in kf_first:
                kf_first[vid] = kf_idx
            kf_count[vid] += 1
            ann_count[vid] += len(self._anns_by_image.get(kf['id'], []))

        video_meta = {v['id']: v for v in self.coco.get('videos', [])}
        seen = set()
        for kf in self.keyframes:
            vid = kf['video_id']
            if vid in seen:
                continue
            seen.add(vid)
            vm = video_meta.get(vid, {})
            name = vm.get('file_name') or vm.get('name') or f"video_{vid}"
            self._video_list.append((vid, name, kf_first[vid], kf_count[vid], ann_count[vid]))

    # ------------------------------------------------------------------
    # Data helpers
    # ------------------------------------------------------------------

    def _coco_anns_to_boxes(self, image_id: int) -> List[BBox]:
        boxes = []
        for ann in self._anns_by_image.get(image_id, []):
            x, y, w, h = ann['bbox']
            boxes.append(BBox(
                x1=int(x), y1=int(y),
                x2=int(x + w), y2=int(y + h),
                class_id=ann['category_id'],
                ann_id=ann['id'],
                attributes=dict(ann.get('attributes', {'occluded': 3})),
                extra={k: v for k, v in ann.items() if k not in self._CORE_KEYS},
            ))
        return boxes

    def _boxes_to_coco_anns(self, image_id: int, boxes: List[BBox]) -> List[dict]:
        anns = []
        for box in boxes:
            w = box.x2 - box.x1
            h = box.y2 - box.y1
            anns.append({
                **box.extra,
                'id': box.ann_id,
                'image_id': image_id,
                'category_id': box.class_id,
                'bbox': [box.x1, box.y1, w, h],
                'area': w * h,
                'iscrowd': 0,
                'attributes': box.attributes,
            })
        return anns

    def _get_frame_image(self, video_id: int, frame_index: int) -> Optional[np.ndarray]:
        img_meta = self._img_by_video_frame.get((video_id, frame_index))
        if img_meta is None:
            return None
        img_path = self.images_dir / img_meta['file_name']
        img = cv2.imread(str(img_path))
        return img  # None if file not found

    # ------------------------------------------------------------------
    # Navigation
    # ------------------------------------------------------------------

    def load_keyframe(self, index: int):
        if not (0 <= index < len(self.keyframes)):
            return
        self.current_index = index
        self.neighbor_offset = 0
        self.selected_idx = None
        self.drawing = False
        self.draw_start = None
        self.draw_current = None

        kf = self.keyframes[index]
        self.current_image = self._get_frame_image(kf['video_id'], kf['frame_index'])
        self.current_boxes = self._coco_anns_to_boxes(kf['id'])
        n_ann = len(self.current_boxes)
        print(f"[{index + 1}/{len(self.keyframes)}] "
              f"video={kf['video_id']} frame={kf['frame_index']} "
              f"| {n_ann} annotation(s) | {kf['file_name']}")

    def next_keyframe(self):
        if self.current_index < len(self.keyframes) - 1:
            self._flush_current()
            self.load_keyframe(self.current_index + 1)

    def prev_keyframe(self):
        if self.current_index > 0:
            self._flush_current()
            self.load_keyframe(self.current_index - 1)

    def skip_keyframes(self, step: int):
        new_index = max(0, min(len(self.keyframes) - 1, self.current_index + step))
        if new_index != self.current_index:
            self._flush_current()
            self.load_keyframe(new_index)

    def show_neighbor(self, offset: int):
        """Show a neighboring frame (offset <= 0). 0 = keyframe."""
        offset = max(-5, min(0, offset))
        kf = self.keyframes[self.current_index]
        target_frame = kf['frame_index'] + offset
        img = self._get_frame_image(kf['video_id'], target_frame)
        if img is None:
            print(f"No image at offset {offset} (frame {target_frame})")
            return
        self.current_image = img
        self.neighbor_offset = offset
        label = "keyframe" if offset == 0 else f"neighbor {offset:+d}"
        print(f"Showing {label} (frame {target_frame})")

    def flip_through_neighbors(self):
        """Animate frames -5..0 at ~30ms each, then stay on keyframe."""
        kf = self.keyframes[self.current_index]
        for offset in range(-5, 1):
            img = self._get_frame_image(kf['video_id'], kf['frame_index'] + offset)
            if img is None:
                continue
            self.current_image = img
            self.neighbor_offset = offset
            cv2.imshow("COCO Review", self.draw_frame())
            cv2.waitKey(30)
        # Return to keyframe
        self.show_neighbor(0)

    # ------------------------------------------------------------------
    # Edit operations
    # ------------------------------------------------------------------

    def _flush_current(self):
        """Write current in-memory boxes back to the working annotation dict."""
        kf = self.keyframes[self.current_index]
        self._anns_by_image[kf['id']] = self._boxes_to_coco_anns(kf['id'], self.current_boxes)
        self._modified = True

    def _add_box(self, x1: int, y1: int, x2: int, y2: int):
        ann_id = self._next_ann_id
        self._next_ann_id += 1
        box = BBox(x1, y1, x2, y2, self.current_class_id, ann_id=ann_id)
        self.current_boxes.append(box)
        self._flush_current()
        print(f"Added {self._cat_name(self.current_class_id)} box (id={ann_id})")

    def delete_selected(self):
        if self.selected_idx is None:
            return
        removed = self.current_boxes.pop(self.selected_idx)
        self.selected_idx = None
        self._flush_current()
        print(f"Deleted annotation id={removed.ann_id}")

    def change_selected_class(self):
        if self.selected_idx is None:
            return
        box = self.current_boxes[self.selected_idx]
        box.class_id = self.current_class_id
        self._flush_current()
        print(f"Changed class to {self._cat_name(self.current_class_id)}")

    def save(self):
        """Write all edits back to the COCO JSON file."""
        self._flush_current()
        # Rebuild flat annotation list from working dict
        all_anns = []
        for anns in self._anns_by_image.values():
            all_anns.extend(anns)
        output = copy.deepcopy(self.coco)
        output['annotations'] = all_anns
        if not self._backup_done and self.coco_json_path.exists():
            bak = self.coco_json_path.with_suffix(self.coco_json_path.suffix + '.bak')
            bak.write_bytes(self.coco_json_path.read_bytes())
            self._backup_done = True
        tmp = self.coco_json_path.with_suffix(self.coco_json_path.suffix + '.tmp')
        with open(tmp, 'w') as f:
            json.dump(output, f, indent=2)
        os.replace(tmp, self.coco_json_path)  # atomic: a crash never leaves a half-written file
        self._modified = False
        print(f"Saved {len(all_anns)} annotations to {self.coco_json_path}")

    # ------------------------------------------------------------------
    # Mouse
    # ------------------------------------------------------------------

    def on_mouse(self, event, x: int, y: int, flags, _param):
        img_x = x - self.img_offset_x
        img_y = y - self.img_offset_y

        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.draw_start = (img_x, img_y)
            self.draw_current = (img_x, img_y)

        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            self.draw_current = (img_x, img_y)

        elif event == cv2.EVENT_LBUTTONUP and self.drawing:
            self.drawing = False
            if self.draw_start and self.draw_current:
                dx = abs(self.draw_current[0] - self.draw_start[0])
                dy = abs(self.draw_current[1] - self.draw_start[1])
                if max(dx, dy) > self.drag_threshold:
                    # Draw new box (only on keyframe)
                    if self.neighbor_offset == 0:
                        x1 = min(self.draw_start[0], self.draw_current[0])
                        y1 = min(self.draw_start[1], self.draw_current[1])
                        x2 = max(self.draw_start[0], self.draw_current[0])
                        y2 = max(self.draw_start[1], self.draw_current[1])
                        if x2 - x1 > 5 and y2 - y1 > 5:
                            self._add_box(x1, y1, x2, y2)
                    else:
                        print("Switch to keyframe (W) to add boxes")
                else:
                    # Click — select
                    self.selected_idx = self._find_box_at(img_x, img_y)
            self.draw_start = None
            self.draw_current = None

        elif event == cv2.EVENT_RBUTTONDOWN:
            idx = self._find_box_at(img_x, img_y)
            if idx is not None:
                self.selected_idx = idx
                self.delete_selected()

    def _find_box_at(self, x: int, y: int) -> Optional[int]:
        best_idx = None
        best_area = float('inf')
        for i, box in enumerate(self.current_boxes):
            if box.x1 <= x <= box.x2 and box.y1 <= y <= box.y2:
                area = (box.x2 - box.x1) * (box.y2 - box.y1)
                if area < best_area:
                    best_area = area
                    best_idx = i
        return best_idx

    # ------------------------------------------------------------------
    # Navigator
    # ------------------------------------------------------------------

    def open_navigator(self):
        """Open the video navigator overlay, pre-selecting the current video."""
        kf = self.keyframes[self.current_index]
        current_vid = kf['video_id']
        for i, (vid, *_) in enumerate(self._video_list):
            if vid == current_vid:
                self._nav_cursor = i
                break
        self._nav_scroll = max(0, self._nav_cursor - 5)
        self._nav_mode = True

    def close_navigator(self):
        self._nav_mode = False

    def jump_to_video(self, video_list_idx: int):
        """Jump to the first keyframe of the selected video."""
        if not (0 <= video_list_idx < len(self._video_list)):
            return
        _, _, first_kf_idx, _, _ = self._video_list[video_list_idx]
        self._flush_current()
        self.load_keyframe(first_kf_idx)
        self._nav_mode = False

    def handle_nav_key(self, key: int) -> bool:
        """Handle a key press while navigator is open. Returns True if consumed."""
        if key == 27:          # Escape — close without jumping
            self.close_navigator()
        elif key == 13:        # Enter — jump to selected video
            self.jump_to_video(self._nav_cursor)
        elif key == 82 or key == ord('w'):   # Up arrow or W
            self._nav_cursor = max(0, self._nav_cursor - 1)
            if self._nav_cursor < self._nav_scroll:
                self._nav_scroll = self._nav_cursor
        elif key == 84 or key == ord('s'):   # Down arrow or S
            self._nav_cursor = min(len(self._video_list) - 1, self._nav_cursor + 1)
        else:
            return False
        return True

    def _draw_navigator_overlay(self, frame: np.ndarray) -> np.ndarray:
        """Draw the video navigator as a semi-transparent overlay."""
        H, W = frame.shape[:2]

        # Panel dimensions
        panel_w = min(900, W - 80)
        row_h = 28
        max_visible = 20
        header_h = 50
        footer_h = 36
        panel_h = header_h + max_visible * row_h + footer_h
        px = (W - panel_w) // 2
        py = (H - panel_h) // 2

        # Semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (px, py), (px + panel_w, py + panel_h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.88, frame, 0.12, 0, frame)

        # Panel border
        cv2.rectangle(frame, (px, py), (px + panel_w, py + panel_h), (180, 180, 180), 2)

        # Header
        cv2.putText(frame, "Video Navigator  (Up/Down: move  Enter: jump  Esc: close)",
                    (px + 12, py + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
        cv2.line(frame, (px, py + header_h - 4), (px + panel_w, py + header_h - 4), (100, 100, 100), 1)

        # Scroll: keep cursor visible
        if self._nav_cursor >= self._nav_scroll + max_visible:
            self._nav_scroll = self._nav_cursor - max_visible + 1

        # Column header
        col_x = [px + 10, px + 100, px + 460, px + 580, px + 700]
        col_labels = ["ID", "Name", "Keyframes", "Annotations", "Progress"]
        for lbl, cx in zip(col_labels, col_x):
            cv2.putText(frame, lbl, (cx, py + header_h + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 160, 160), 1)
        cv2.line(frame, (px, py + header_h + 18), (px + panel_w, py + header_h + 18), (80, 80, 80), 1)

        current_vid = self.keyframes[self.current_index]['video_id']

        for row_i in range(max_visible):
            list_idx = self._nav_scroll + row_i
            if list_idx >= len(self._video_list):
                break
            vid, name, first_kf_idx, kf_cnt, ann_cnt = self._video_list[list_idx]
            ry = py + header_h + 20 + (row_i + 1) * row_h

            is_cursor = (list_idx == self._nav_cursor)
            is_current = (vid == current_vid)

            if is_cursor:
                cv2.rectangle(frame, (px + 2, ry - row_h + 4), (px + panel_w - 2, ry + 4),
                              (60, 80, 120), -1)
            elif is_current:
                cv2.rectangle(frame, (px + 2, ry - row_h + 4), (px + panel_w - 2, ry + 4),
                              (30, 60, 30), -1)

            text_color = (255, 255, 255) if is_cursor else (200, 220, 200) if is_current else (180, 180, 180)
            marker = ">" if is_cursor else ("*" if is_current else " ")

            name_truncated = name[:40] if len(name) > 40 else name
            row_texts = [
                (col_x[0], f"{marker}{vid}"),
                (col_x[1], name_truncated),
                (col_x[2], str(kf_cnt)),
                (col_x[3], str(ann_cnt)),
            ]
            for cx, txt in row_texts:
                cv2.putText(frame, txt, (cx, ry), cv2.FONT_HERSHEY_SIMPLEX, 0.44, text_color, 1)

            # Mini progress bar: where we are in this video
            kf_cur = self.current_index - first_kf_idx
            if is_current and kf_cnt > 1:
                bar_x = col_x[4]
                bar_w = panel_w - (bar_x - px) - 20
                bar_h = 8
                bar_y = ry - 8
                cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1)
                fill = int(bar_w * kf_cur / (kf_cnt - 1))
                cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill, bar_y + bar_h), (0, 200, 100), -1)

        # Scroll indicator
        if len(self._video_list) > max_visible:
            total = len(self._video_list)
            sb_x = px + panel_w - 10
            sb_top = py + header_h + 20 + row_h
            sb_bot = py + header_h + 20 + (max_visible + 1) * row_h
            sb_h = sb_bot - sb_top
            thumb_top = sb_top + int(sb_h * self._nav_scroll / total)
            thumb_bot = sb_top + int(sb_h * (self._nav_scroll + max_visible) / total)
            cv2.rectangle(frame, (sb_x, sb_top), (sb_x + 6, sb_bot), (60, 60, 60), -1)
            cv2.rectangle(frame, (sb_x, thumb_top), (sb_x + 6, thumb_bot), (140, 140, 140), -1)

        # Footer
        footer_y = py + panel_h - 10
        cv2.putText(frame, f"{len(self._video_list)} videos | cursor {self._nav_cursor + 1}",
                    (px + 12, footer_y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 120, 120), 1)

        return frame

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------

    def _cat_name(self, cat_id: int) -> str:
        return self.categories.get(cat_id, str(cat_id))

    def draw_frame(self) -> np.ndarray:
        kf = self.keyframes[self.current_index]

        if self.current_image is None:
            placeholder = np.zeros((1080, 1920, 3), dtype=np.uint8)
            cv2.putText(placeholder, f"Image not found: {kf['file_name']}",
                        (50, 540), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 2)
            img_h, img_w = placeholder.shape[:2]
            base_img = placeholder
        else:
            base_img = self.current_image
            img_h, img_w = base_img.shape[:2]

        canvas_w = img_w + 2 * self.border_thickness
        canvas_h = img_h + 2 * self.border_thickness + self.status_bar_height + self.help_bar_height
        frame = np.full((canvas_h, canvas_w, 3), self.COLOR_UI_BG, dtype=np.uint8)

        ox, oy = self.img_offset_x, self.img_offset_y
        frame[oy:oy + img_h, ox:ox + img_w] = base_img

        # Draw annotations (only visible on keyframe; neighbor is annotation-free display)
        if self.neighbor_offset == 0:
            for i, box in enumerate(self.current_boxes):
                is_sel = (i == self.selected_idx)
                color = self.COLOR_SELECTED if is_sel else self.COLOR_ANN
                thick = 3 if is_sel else 2
                x1, y1, x2, y2 = box.x1 + ox, box.y1 + oy, box.x2 + ox, box.y2 + oy
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
                lbl = self._cat_name(box.class_id)
                (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(frame, (x1, y1 - th - 4), (x1 + tw + 4, y1), color, -1)
                cv2.putText(frame, lbl, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        # Drawing preview
        if self.drawing and self.draw_start and self.draw_current:
            px1 = min(self.draw_start[0], self.draw_current[0]) + ox
            py1 = min(self.draw_start[1], self.draw_current[1]) + oy
            px2 = max(self.draw_start[0], self.draw_current[0]) + ox
            py2 = max(self.draw_start[1], self.draw_current[1]) + oy
            cv2.rectangle(frame, (px1, py1), (px2, py2), self.COLOR_DRAWING, 2)

        # Border color: cyan for neighbor, class color for keyframe
        if self.neighbor_offset != 0:
            border_color = self.COLOR_NEIGHBOR
        else:
            border_color = self.CLASS_COLORS.get(self.current_class_id, (255, 255, 255))
        cv2.rectangle(frame,
                      (ox - self.border_thickness, oy - self.border_thickness),
                      (ox + img_w + self.border_thickness - 1, oy + img_h + self.border_thickness - 1),
                      border_color, self.border_thickness)

        # Status bar
        neighbor_tag = f" [NEIGHBOR {self.neighbor_offset:+d}]" if self.neighbor_offset != 0 else ""
        modified_tag = " [UNSAVED]" if self._modified else ""
        status = (f"[{self.current_index + 1}/{len(self.keyframes)}] "
                  f"vid={kf['video_id']} frame={kf['frame_index']} | "
                  f"{kf['file_name']} | "
                  f"Annotations: {len(self.current_boxes)} | "
                  f"Class: {self._cat_name(self.current_class_id)} ({self.current_class_id})"
                  f"{neighbor_tag}{modified_tag}")
        cv2.putText(frame, status, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, self.COLOR_UI_TEXT, 1)

        # Help bar
        help_text = ("A/D:Navigate | Y/Shift+Y:Skip±10 | Q/E:Neighbors | W:Keyframe | F:Animate | V:VideoNav | "
                     "Drag:Draw | Del:Delete | C:ChangeClass | 0-9:Class | S:Save | Esc:Save&Quit")
        cv2.putText(frame, help_text, (10, canvas_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1)

        if self._nav_mode:
            frame = self._draw_navigator_overlay(frame)

        return frame

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self):
        cv2.namedWindow("COCO Review", cv2.WINDOW_NORMAL)
        cv2.setMouseCallback("COCO Review", self.on_mouse)
        self.load_keyframe(0)

        print("\n=== COCO Annotation Review ===")
        print("Green boxes: existing annotations")
        print("Drag to add a box | Right-click to delete | C to reclassify selected")
        print("Q/E: step neighbor frames | F: animate | W: back to keyframe")
        print("S: save | Esc: save & quit\n")

        while True:
            frame = self.draw_frame()
            cv2.imshow("COCO Review", frame)
            key = cv2.waitKey(50) & 0xFF

            if key == 255:
                continue

            # Navigator overlay consumes keys when open
            if self._nav_mode:
                self.handle_nav_key(key)
                continue

            if key == 27:  # Escape
                break
            elif key == ord('v'):
                self.open_navigator()
            elif key == ord('a') or key == 81:  # Left arrow
                self.prev_keyframe()
            elif key == ord('d') or key == 83:  # Right arrow
                self.next_keyframe()
            elif key == ord('x'):
                self.skip_keyframes(+10)
            elif key == ord('y'):
                self.skip_keyframes(-10)
            elif key == ord('q'):
                self.show_neighbor(self.neighbor_offset - 1)
            elif key == ord('e'):
                self.show_neighbor(self.neighbor_offset + 1)
            elif key == ord('w'):
                self.show_neighbor(0)
            elif key == ord('f'):
                self.flip_through_neighbors()
            elif key == ord('c'):
                self.change_selected_class()
            elif key == ord('s'):
                self.save()
            elif key == 127 or key == 8:  # Delete / Backspace
                self.delete_selected()
            elif ord('0') <= key <= ord('9'):
                cid = key - ord('0')
                if cid in self.categories:
                    self.current_class_id = cid
                    print(f"Active class: {self._cat_name(cid)} ({cid})")
                else:
                    print(f"Class {cid} is not a valid category {sorted(self.categories)}")

        self.save()
        cv2.destroyAllWindows()
        print("Done.")


def main():
    p = argparse.ArgumentParser(description="Review and edit BuzzSet COCO keyframe annotations.")
    p.add_argument("--ann", required=True, help="COCO annotation JSON (edited in place)")
    p.add_argument("--images", required=True, help="folder that image file_name entries are relative to (BuzzSet/videos)")
    args = p.parse_args()

    reviewer = CocoAnnotationReviewer(coco_json=args.ann, images_dir=args.images)
    reviewer.run()


if __name__ == "__main__":
    main()
