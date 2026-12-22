# Phase 2 · Collect your own photographs

## Start with four photos

Choose one desk near a window. Call this setup **S01**. Use the normal camera in JPEG mode. Turn off portrait effects, filters and beauty mode. If your camera saves HEIC, choose a JPEG setting such as **Most Compatible** before shooting. Changing a filename cannot convert an image to JPEG.

Place **one item at a time** on the desk. Take a clear overhead photo with the entire object in focus and a small margin around it. Remove that item before placing the next one. Keep faces, private documents and screens with personal information out of view.

| Photo | Save a copy as | Check before moving on |
| --- | --- | --- |
| Stapler | `stapler_001.jpg` | Both ends and the base fit in the frame. |
| Pen | `pen_001.jpg` | Tip and clip or cap are visible. |
| Pencil | `pencil_001.jpg` | You can see the wood around the pencil tip. Match the pen's angle and distance. |
| Glasses | `glasses_001.jpg` | Both lenses and the full frame are visible. Lay the glasses on the desk. |

**Pause after those four.** Zoom in to check the tips and edges. Retake anything blurry, cut off or showing another pen, pencil, stapler or pair of glasses. Keep the originals on your device or in a private folder named `raw_photos`. Resizing and drawing boxes come later.

## Record the scene

A scene groups photos taken in the same setup. Later, keeping all its photos together prevents nearly identical views from appearing in both training and testing.

- All four of the first photos belong to `S01`. Changing only the angle or moving the item across the same desk keeps the same scene.
- Record one row per saved photo in [data/scenes.csv](data/scenes.csv). For example, once you have saved the first pen photo, its row will be `pen_001.jpg,S01`. Keep the column names `filename,scene`.
- You can use the [offline checklist](tools/photo-checklist/index.html) to do this. On GitHub, select **Download raw file** and open the HTML file in a browser. Tick only photos you have actually saved under the displayed names. **Export scene log** saves your checked rows as `scenes.csv`. Keep this CSV with your files as a backup. The checklist never opens your photos or writes to GitHub.
- Before changing scenes, check that the filenames in the exported CSV match your saved JPEGs. Keep the full-resolution originals.

## After the first check

One way to reach about **80 photos per class** is 16 different scenes × 5 views × 4 objects = 320 photos. This is a suggested plan. A scene contains all four classes, photographed separately. Use a new scene ID for a genuinely different setup and keep increasing the file numbers for each class.

| View within S01 | Numbers for each class | What to change |
| --- | --- | --- |
| 1 | `001` | Straight overhead, near the centre. |
| 2 | `002` | Closer, with the whole object still visible. |
| 3 | `003` | Angle the camera and rotate the object diagonally. |
| 4 | `004` | Step back and move the object toward a corner. |
| 5 | `005` | Change orientation and add a book or cable. Keep it clear of the object. |

The next scene uses numbers `006` through `010`. Keep the pen and pencil views comparable. Across scenes, try two or three physical examples per class, five or more backgrounds, different distances, window light, indoor lighting and dimmer conditions. Show glasses both folded and open. Avoid near-duplicates and frames pulled from a video.

Use only real photographs you take in this phase. Public datasets, resizing, labelling and splitting are separate steps.
