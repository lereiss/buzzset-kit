# BuzzSet — Annotation Guide

Annotation guidelines for the BuzzSet pollinator detection set.
Annotation Tool: [annotate_frames.py](../src/buzzset_kit/annotation/annotate_frames.py)
 (`buzzset-annotate`, controls listed in its docstring see README).

**Task:** for every keyframe, draw one tight bounding box around every
visible pollinator of these four classes — `bee`, `bumblebee`, `hoverfly`,
`moth`.

---

## 1. Overview

| Property | Value |
| --- | --- |
| Used Frames | Key frame and its 5  *preceding* frames |
| Resolution | 1920 × 1080|
| Annotation format | Extended COCO format |
| Classes | 4 (`bee`, `bumblebee`, `hoverfly`,`moth`) |



> **Only keyframes carry annotations.** `is_keyframe: true` in the JSON. The tool
> refuses to create boxes while you are on a neighbor frame and prints
> `Switch to keyframe (W) to add boxes`. Neighbor frames exist so you can identify insects by their motion

---

## 2. Classes

| ID | Key | Class | Box color in tool |
| --- | --- | --- | --- |
| 1 | `1` | `bee` | orange |
| 2 | `2` | `bumblebee` | yellow |
| 3 | `3` | `hoverfly` | blue |
| 4 | `4` | `moth` | magenta |

For reference: For each class 30 random crops are displayed below. They are extracted from the training set.
### 2.1 Distinguishing features

Judge on **body shape and color, hairiness, flight behavior and motion**

**`bee` (1)** — Apis mellifera
- Slimmer and smaller than a bumblebee, bulikier than a hoverfly
-  moderately hairy thorax, abdomen with alternating amber/brown and dark bands
- **Long, elbowed antennae** (compare: hoverflies have very short, stubby antennae).
- Two pairs of wings, folded back over the abdomen when landed.
- Usually lands and crawls on the flower; does not hover motionless in mid-air.

<details open><summary>30 random training-set examples: <code>bee</code></summary>
<p>
<img src="img/class_examples/bee/bee00.jpg" height="80">
<img src="img/class_examples/bee/bee01.jpg" height="80">
<img src="img/class_examples/bee/bee02.jpg" height="80">
<img src="img/class_examples/bee/bee03.jpg" height="80">
<img src="img/class_examples/bee/bee04.jpg" height="80">
<img src="img/class_examples/bee/bee05.jpg" height="80">
<img src="img/class_examples/bee/bee06.jpg" height="80">
<img src="img/class_examples/bee/bee07.jpg" height="80">
<img src="img/class_examples/bee/bee08.jpg" height="80">
<img src="img/class_examples/bee/bee09.jpg" height="80">
<img src="img/class_examples/bee/bee10.jpg" height="80">
<img src="img/class_examples/bee/bee11.jpg" height="80">
<img src="img/class_examples/bee/bee12.jpg" height="80">
<img src="img/class_examples/bee/bee13.jpg" height="80">
<img src="img/class_examples/bee/bee14.jpg" height="80">
<img src="img/class_examples/bee/bee15.jpg" height="80">
<img src="img/class_examples/bee/bee16.jpg" height="80">
<img src="img/class_examples/bee/bee17.jpg" height="80">
<img src="img/class_examples/bee/bee18.jpg" height="80">
<img src="img/class_examples/bee/bee19.jpg" height="80">
<img src="img/class_examples/bee/bee20.jpg" height="80">
<img src="img/class_examples/bee/bee21.jpg" height="80">
<img src="img/class_examples/bee/bee22.jpg" height="80">
<img src="img/class_examples/bee/bee23.jpg" height="80">
<img src="img/class_examples/bee/bee24.jpg" height="80">
<img src="img/class_examples/bee/bee25.jpg" height="80">
<img src="img/class_examples/bee/bee26.jpg" height="80">
<img src="img/class_examples/bee/bee27.jpg" height="80">
<img src="img/class_examples/bee/bee28.jpg" height="80">
<img src="img/class_examples/bee/bee29.jpg" height="80">
</p>
</details>


**`bumblebee` (2)** — Bombus
- Round, bulky, densely hairy thorax and abdomen, broad bands, sometimes with a pale tail.
- Distinctly larger than a honeybee in the same scene

<details open><summary>30 random training-set examples: <code>bumblebee</code></summary>
<p>
<img src="img/class_examples/bumblebee/bumblebee00.jpg" height="80">
<img src="img/class_examples/bumblebee/bumblebee01.jpg" height="80">
<img src="img/class_examples/bumblebee/bumblebee02.jpg" height="80">
<img src="img/class_examples/bumblebee/bumblebee03.jpg" height="80">
<img src="img/class_examples/bumblebee/bumblebee04.jpg" height="80">
<img src="img/class_examples/bumblebee/bumblebee05.jpg" height="80">
<img src="img/class_examples/bumblebee/bumblebee06.jpg" height="80">
<img src="img/class_examples/bumblebee/bumblebee07.jpg" height="80">
<img src="img/class_examples/bumblebee/bumblebee08.jpg" height="80">
<img src="img/class_examples/bumblebee/bumblebee09.jpg" height="80">
<img src="img/class_examples/bumblebee/bumblebee10.jpg" height="80">
<img src="img/class_examples/bumblebee/bumblebee11.jpg" height="80">
<img src="img/class_examples/bumblebee/bumblebee12.jpg" height="80">
<img src="img/class_examples/bumblebee/bumblebee13.jpg" height="80">
<img src="img/class_examples/bumblebee/bumblebee14.jpg" height="80">
<img src="img/class_examples/bumblebee/bumblebee15.jpg" height="80">
<img src="img/class_examples/bumblebee/bumblebee16.jpg" height="80">
<img src="img/class_examples/bumblebee/bumblebee17.jpg" height="80">
<img src="img/class_examples/bumblebee/bumblebee18.jpg" height="80">
<img src="img/class_examples/bumblebee/bumblebee19.jpg" height="80">
<img src="img/class_examples/bumblebee/bumblebee20.jpg" height="80">
<img src="img/class_examples/bumblebee/bumblebee21.jpg" height="80">
<img src="img/class_examples/bumblebee/bumblebee22.jpg" height="80">
<img src="img/class_examples/bumblebee/bumblebee23.jpg" height="80">
<img src="img/class_examples/bumblebee/bumblebee24.jpg" height="80">
<img src="img/class_examples/bumblebee/bumblebee25.jpg" height="80">
<img src="img/class_examples/bumblebee/bumblebee26.jpg" height="80">
<img src="img/class_examples/bumblebee/bumblebee27.jpg" height="80">
<img src="img/class_examples/bumblebee/bumblebee28.jpg" height="80">
<img src="img/class_examples/bumblebee/bumblebee29.jpg" height="80">
</p>
</details>


**`hoverfly` (3)** — Syrphidae
- very diverse label,full family of the hoverflies, mimicry of wasp and bees - wing pair, held out at an angle from the body when landed.
- Large eyes covering most of the head; **very short, stubby antennae** 
- Body typically shiny/waxy rather than furry, often flattened; sharp-edged yellow and black markings.
- **Hovers motionless in mid-air**, and often flies sideways from their hoveringpoint. If it holds a fixed position in the air across the neighbor frames, it is almost certainly a hoverfly.

<details open><summary>30 random training-set examples: <code>hoverfly</code></summary>
<p>
<img src="img/class_examples/hoverfly/hoverfly00.jpg" height="80">
<img src="img/class_examples/hoverfly/hoverfly01.jpg" height="80">
<img src="img/class_examples/hoverfly/hoverfly02.jpg" height="80">
<img src="img/class_examples/hoverfly/hoverfly03.jpg" height="80">
<img src="img/class_examples/hoverfly/hoverfly04.jpg" height="80">
<img src="img/class_examples/hoverfly/hoverfly05.jpg" height="80">
<img src="img/class_examples/hoverfly/hoverfly06.jpg" height="80">
<img src="img/class_examples/hoverfly/hoverfly07.jpg" height="80">
<img src="img/class_examples/hoverfly/hoverfly08.jpg" height="80">
<img src="img/class_examples/hoverfly/hoverfly09.jpg" height="80">
<img src="img/class_examples/hoverfly/hoverfly10.jpg" height="80">
<img src="img/class_examples/hoverfly/hoverfly11.jpg" height="80">
<img src="img/class_examples/hoverfly/hoverfly12.jpg" height="80">
<img src="img/class_examples/hoverfly/hoverfly13.jpg" height="80">
<img src="img/class_examples/hoverfly/hoverfly14.jpg" height="80">
<img src="img/class_examples/hoverfly/hoverfly15.jpg" height="80">
<img src="img/class_examples/hoverfly/hoverfly16.jpg" height="80">
<img src="img/class_examples/hoverfly/hoverfly17.jpg" height="80">
<img src="img/class_examples/hoverfly/hoverfly18.jpg" height="80">
<img src="img/class_examples/hoverfly/hoverfly19.jpg" height="80">
<img src="img/class_examples/hoverfly/hoverfly20.jpg" height="80">
<img src="img/class_examples/hoverfly/hoverfly21.jpg" height="80">
<img src="img/class_examples/hoverfly/hoverfly22.jpg" height="80">
<img src="img/class_examples/hoverfly/hoverfly23.jpg" height="80">
<img src="img/class_examples/hoverfly/hoverfly24.jpg" height="80">
<img src="img/class_examples/hoverfly/hoverfly25.jpg" height="80">
<img src="img/class_examples/hoverfly/hoverfly26.jpg" height="80">
<img src="img/class_examples/hoverfly/hoverfly27.jpg" height="80">
<img src="img/class_examples/hoverfly/hoverfly28.jpg" height="80">
<img src="img/class_examples/hoverfly/hoverfly29.jpg" height="80">
</p>
</details>


**`moth` (4)** - Autographa Gamma
- Butterfly like but dull brown/grey body and wings
- Thread-like or feathery antennae; fluffy body
- much bigger than the other classes

<details open><summary>30 random training-set examples: <code>moth</code></summary>
<p>
<img src="img/class_examples/moth/moth00.jpg" height="80">
<img src="img/class_examples/moth/moth01.jpg" height="80">
<img src="img/class_examples/moth/moth02.jpg" height="80">
<img src="img/class_examples/moth/moth03.jpg" height="80">
<img src="img/class_examples/moth/moth04.jpg" height="80">
<img src="img/class_examples/moth/moth05.jpg" height="80">
<img src="img/class_examples/moth/moth06.jpg" height="80">
<img src="img/class_examples/moth/moth07.jpg" height="80">
<img src="img/class_examples/moth/moth08.jpg" height="80">
<img src="img/class_examples/moth/moth09.jpg" height="80">
<img src="img/class_examples/moth/moth10.jpg" height="80">
<img src="img/class_examples/moth/moth11.jpg" height="80">
<img src="img/class_examples/moth/moth12.jpg" height="80">
<img src="img/class_examples/moth/moth13.jpg" height="80">
<img src="img/class_examples/moth/moth14.jpg" height="80">
<img src="img/class_examples/moth/moth15.jpg" height="80">
<img src="img/class_examples/moth/moth16.jpg" height="80">
<img src="img/class_examples/moth/moth17.jpg" height="80">
<img src="img/class_examples/moth/moth18.jpg" height="80">
<img src="img/class_examples/moth/moth19.jpg" height="80">
<img src="img/class_examples/moth/moth20.jpg" height="80">
<img src="img/class_examples/moth/moth21.jpg" height="80">
<img src="img/class_examples/moth/moth22.jpg" height="80">
<img src="img/class_examples/moth/moth23.jpg" height="80">
<img src="img/class_examples/moth/moth24.jpg" height="80">
<img src="img/class_examples/moth/moth25.jpg" height="80">
<img src="img/class_examples/moth/moth26.jpg" height="80">
<img src="img/class_examples/moth/moth27.jpg" height="80">
<img src="img/class_examples/moth/moth28.jpg" height="80">
<img src="img/class_examples/moth/moth29.jpg" height="80">
</p>
</details>


---

## 3. What to label

**Label:**
- Every individual of the four classes that a human can identify
- Insects that are landed, crawling, in flight, partially hidden behind a flower,  or cut off at the image border.
- Motion-blurred individuals, **as long as the class is still recognizable**.
- Each individual separately when several overlap. One box per animal, never a group box.

**Do not label:**
- Any other insect like flies (non-syrphid), wasps, hornets, beetles, butterflies,
  ants, grasshoppers.


---

## 4. Box geometry

1. **Tight.** The box is the smallest axis-aligned rectangle containing all visible
   parts of the animal — head, body, legs, and wings. No deliberate padding.
2. **Include extended wings and legs** when they are **visible**.
   
   **Sometimes the wings arent visible**. In then case only draw the box around the body.

   ![box including wings](img/with_wings.png)![box around the body only](img/without_wings.png)
 

4. **Occlusion.** Box only the visible extent. Do **not** guess the hidden outline of an insect that is half behind a leaf. If two disconnected parts of the same animal are visible through a gap, draw one box spanning both.
5. **Overlap is allowed.** Two boxes may overlap heavily when two insects sit on the same flower
6. **Minimum size.** The tool discards any drag smaller than ~6 px in either dimension.

---

## 5. Ambiguous and hard cases

Work through these in order before deciding:

1. **Use temporal context.** Press `Q`/`E` to step through the 5 preceding frames, or
   `F` to animate them. Motion reveals insects that are invisible in a still frame.
2. **Compare against the example crops** in §2.1 at a similar crop size.
3. **Still unsure between two of the four classes?** Pick the more likely one and box it. A tight box with a plausible class beats a missing annotation.
4. **Unsure whether it is one of the four classes at all** (could be a wasp, could be a bee)? **Leave it unlabeled.** Precision on the four classes matters more than recall on unidentifiable specks.






## 6. Working session

Recommended loop, one video at a time:

1. `buzzset-annotate --ann annotations/valid.json --images /path/to/BuzzSet/videos`
2. `V` → pick the video → `Enter`.
3. On each keyframe:
   - `F` to animate the neighbors and see what moves.
   - Press `1`–`4` to select the class, then **drag** the box. The window border shows
     the active class color;
   - Wrong class? Click the box, press the right digit, press `C`.
   - Bad box? Right-click it
4. `D` for the next keyframe, `A` to go back, `X`/`Y` to jump ±10.
5. `Esc` saves and quits. Existing boxes render green, the
   selected box red, the box being drawn magenta.

Box colors while drawing/reviewing (green/red/magenta) indicate *state*, not class — the
class colors in §2 apply to the window border and labels.

---

## 7. Self-check before finishing a video (annotation section)


- [ ] No keyframe was skipped because "nothing was there" without animating `F` first.
- [ ] Every box is tight
- [ ] Non-target insects (wasps, butterflies, beetles) are unlabeled.


---

## 8. Output format

The tool writes back the same COCO structure it read. One example annotation entry per box:

```json
{
  "id": 1234,
  "image_id": 57,
  "category_id": 2,
  "bbox": [x, y, width, height],
  "area": 4200,
  "iscrowd": 0,
  "attributes": { "occluded": 0 }
}
```

- `bbox` is **`[x, y, width, height]`** in absolute pixels, integers, top-left origin
- `area` is `width * height`.
- `iscrowd` is always `0` — group boxes are not used in this dataset.
- `image_id` must reference an image with `is_keyframe: true`.
- `category_id` ∈ {1, 2, 3, 4}.
---


