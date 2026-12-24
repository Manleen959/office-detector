# Image sources

## Personal photos

The project owner initially supplied 40 photos, with ten for each object. The wood surface is S01 and the tile surface is S02. Each has five views per object. Capture dates were unavailable in the supplied photos.

## Changes for Step 4

The first 52 working copies were corrected for EXIF orientation when present, converted to RGB and resized proportionally with Pillow and Lanczos to a 640-pixel long edge. They were saved as JPEGs at quality 92 without the source metadata. No cropping, padding or bounding boxes were applied. The resize map records input and output filenames, dimensions and scaling. Keep the original ZIPs separately.

## Wikimedia Commons photos

The 12 public photos represent 9.7% of the expanded collection. The table lists the original creators, licence or public-domain status, file pages and versions used before resizing. Keep these credits with the photos.

| Project filename | Photo on Wikimedia Commons | Creator | Licence or status | Original source | Version |
| --- | --- | --- | --- | --- | --- |
| `public_stapler_001.jpg` | [Black Stapler 2024](<https://commons.wikimedia.org/wiki/File:Black_Stapler_2024.jpg>) | DifrancoBarnes | [CC0 1.0](<https://creativecommons.org/publicdomain/zero/1.0/>) | Wikimedia Commons | Original |
| `public_stapler_002.jpg` | [Desk Stapler (54123920024)](<https://commons.wikimedia.org/wiki/File:Desk_Stapler_(54123920024).jpg>) | Tony Webster | [CC BY 2.0](<https://creativecommons.org/licenses/by/2.0/>) | [Flickr](<https://www.flickr.com/photos/diversey/54123920024/>) | Original |
| `public_stapler_003.jpg` | [Stapler (4761466019)](<https://commons.wikimedia.org/wiki/File:Stapler_(4761466019).jpg>) | James Bowe | [CC BY 2.0](<https://creativecommons.org/licenses/by/2.0/>) | [Flickr](<https://www.flickr.com/photos/jamesrbowe/4761466019/>) | Original |
| `public_pen_001.jpg` | [Uncapped black pen](<https://commons.wikimedia.org/wiki/File:Uncapped_black_pen.jpg>) | Corn cheese | [CC0 1.0](<https://creativecommons.org/publicdomain/zero/1.0/>) | Wikimedia Commons | Original |
| `public_pen_002.jpg` | [Caneta preta de ponta fina Pentel Energel](<https://commons.wikimedia.org/wiki/File:Caneta_preta_de_ponta_fina_Pentel_Energel.jpg>) | ProfThainaRocha | [CC BY 4.0](<https://creativecommons.org/licenses/by/4.0/>) | Wikimedia Commons | Original |
| `public_pen_003.jpg` | [Pilot Dr. Grip Gel Pen](<https://commons.wikimedia.org/wiki/File:Pilot_Dr._Grip_Gel_Pen.JPG>) | Donmike10 | [Public domain](<https://commons.wikimedia.org/wiki/File:Pilot_Dr._Grip_Gel_Pen.JPG#Licensing>) | Wikimedia Commons | Original |
| `public_pencil_001.jpg` | [Pencil on notebook](<https://commons.wikimedia.org/wiki/File:Pencil_on_notebook.jpg>) | WikiGrower1 | [CC BY 4.0](<https://creativecommons.org/licenses/by/4.0/>) | Wikimedia Commons | 960 px wide, via Commons |
| `public_pencil_002.jpg` | [A notebook](<https://commons.wikimedia.org/wiki/File:A_notebook.jpg>) | Jan Kahánek | [CC0 1.0](<https://creativecommons.org/publicdomain/zero/1.0/>) | [Unsplash](<https://unsplash.com/photos/g3O5ZtRk2E4>) | Original |
| `public_pencil_003.jpg` | [Sharpened pencil next to sheet paper](<https://commons.wikimedia.org/wiki/File:Sharpened_pencil_next_to_sheet_paper.jpg>) | Thomaseagle | [CC BY 3.0](<https://creativecommons.org/licenses/by/3.0/>) | Wikimedia Commons | 960 px wide, via Commons |
| `public_glasses_001.jpg` | [Reading glasses (30992132360)](<https://commons.wikimedia.org/wiki/File:Reading_glasses_(30992132360).jpg>) | freestocks.org | [CC0 1.0](<https://creativecommons.org/publicdomain/zero/1.0/>) | [Flickr](<https://www.flickr.com/photos/freestocks/30992132360/>) | Original |
| `public_glasses_002.jpg` | [Reading Glasses & Blueprints (8096939321)](<https://commons.wikimedia.org/wiki/File:Reading_Glasses_%26_Blueprints_(8096939321).jpg>) | Simon Q | [CC BY 2.0](<https://creativecommons.org/licenses/by/2.0/>) | [Flickr](<https://www.flickr.com/photos/simononly/8096939321/>) | 960 px wide, via Commons |
| `public_glasses_003.jpg` | [Reading-Glasses](<https://commons.wikimedia.org/wiki/File:Reading-Glasses.jpg>) | Evan-Amos | [Public domain](<https://commons.wikimedia.org/wiki/File:Reading-Glasses.jpg#Licensing>) | Wikimedia Commons | 960 px wide, via Commons |

## Additional stills for the compact CNN

The project owner provided six WhatsApp recordings dated 24 December 2026. The four hand recordings provided eight stills per class, 32 in total. For the kitchen and sofa recordings, individual rectangular crops exclude the other objects. They provide 16 and 24 stills respectively. A frame can contribute multiple different crops, each containing exactly one target. All material from one setting stays in one split. No earlier blanket frames are included.

The dataset archive includes data/stills.csv with source filename, zero-based frame number and crop corners in the decoded recording. Maxima are exclusive. Each crop was resized proportionally to a long edge of 640 and saved as RGB JPEG. Upsampling small crops cannot recover lost detail. Boxes were placed by visual inspection with AI assistance and reviewed on contact sheets. No pretrained detector or automatic labelling model was run. Human review is recommended before submission.

The first build guide excluded video frames. This version uses real stills from recordings at the owner's subsequent request. The supplied problem statement excludes video applications and multiple targets per picture. It does not explicitly address the use of single-target crops from personal recordings. Confirm this interpretation before submitting.
