# Data

| Folder | What it is | Source |
|---|---|---|
| `samples/vtest.avi` | 795-frame pedestrian video (768x576, 10 fps) used for the demo and the video experiments | OpenCV sample data, `opencv/samples/data/vtest.avi` |
| `ethucy/` | ETH and UCY pedestrian trajectories, test split of each scene (frame, id, x, y in metres) | ETH: Pellegrini et al., ICCV 2009. UCY: Lerner et al., CGF 2007. Text files as distributed with the Trajectron++ repository |
| `ethucy_val/` | Validation files used only to choose Behind Motion's settings | same as above |

The datasets belong to their authors and are included here only for research and teaching.
Put your own videos in `samples/` and they appear in the app's sample list.
