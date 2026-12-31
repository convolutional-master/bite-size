![Bite Size: on the left, letters and leaves with bites taken out; on the right, grown whole again](docs/banner.jpg)

# Bite Size

**Photograph leaves that insects have eaten. See how much is gone, and watch it grow back.**

[Results](#results) · [Limits](#limits) · [Run it](#run-it) · [How it works](#how-it-works)

![Eleven leaves cut by leafcutter bees grow whole again](docs/bees.gif)

*Real leaves, really cut by leafcutter bees. The new parts are drawn by the program.*

People who study insects and plants measure how much of a leaf has been eaten. Holes are easy. The hard part is the edge: once it is gone, nobody can see where it was. Bite Size pictures the whole leaf from what is left, then measures the difference.

![Left: what is missing. Right: the leaves grown back](docs/before_after.jpg)

You get, for each leaf in the photo:

- the share that was eaten, with the number of bites and holes
- the area in cm², if you type in the length of the longest leaf
- a spreadsheet, and a GIF of the leaves growing back

## Results

Tested once on 340 leaves of 30 species from a separate collection. Each leaf was whole, and a program "ate" between 2 and 83 percent of it, so the true answer is known. Numbers are percentage points away from the truth.

| | Typical miss | Average miss | Within 5 points |
|---|---|---|---|
| **Bite Size** | **2.7** | **8.6** | **61%** |
| Stretch a string round the leaf | 5.4 | 11.5 | 47% |
| Smooth over the gaps | 5.7 | 13.8 | 49% |
| Mirror the other half | 5.8 | 12.3 | 47% |
| Fill the holes only | 12.5 | 19.5 | 33% |
| **Bite Size, starting from the photo** | **2.9** | **8.8** | **60%** |

![Each dot is one test leaf: truly eaten against measured](docs/results.png)

Average miss, by how much was really eaten:

| Truly eaten | Bite Size | Best simple method |
|---|---|---|
| Under 10% | 2.1 | 2.3 (smoothing) |
| 10 to 25% | 4.6 | 4.9 (mirroring) |
| Over 25% | 21.8 | 21.5 (string) |

- **It is good for ordinary bites and poor for heavy damage.** Once more than a quarter is gone, it is no better than the simple string method, and neither can be trusted.
- **When less than a quarter is gone, the typical miss is 1.0 point,** or 1.4 starting from the photo. That was the case for 239 of the 340 leaves.
- **It tends to say too little,** by 6 points on average. Nearly all of that comes from badly eaten leaves, where it is 20 points too low.
- **The bites were made by a computer.** On the real bee-cut leaves the result looks right, but nobody knows the true answer there. That photo also helped to choose the settings.
- **Three of the 30 test species** (Japanese maple, oleander, southern magnolia) were also in the training pictures, as different leaves. Without them the typical miss is 2.6.
- **The step that finds leaves in a photo was built using these same photos,** so the last row of the first table is a little kind to it. The networks and settings never saw them.

## Limits

- **Lay leaves flat on plain paper of a different colour,** photographed from above. Leaves still on the plant do not work.
- **If a whole end of the leaf is gone, the answer is a guess.** Nothing in the photo says how long the leaf was.
- **Deeply lobed leaves are harder.** A gap between two lobes can be taken for a bite.
- **The regrown surface is a drawing.** It is copied from the other half of the leaf, to look at and not to measure.

## Run it

You need Python 3.11 or newer.

```
python -m venv .venv
.venv\Scripts\activate          # macOS and Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m webapp
```

Open http://127.0.0.1:5028. Set `PORT` to use another port. It needs no API key and no graphics card, and photos never leave your computer. A photo of eleven leaves takes about 5 to 10 seconds.

![The app](docs/app.png)

## How it works

![One leaf: the photo, the leaf found, the whole leaf imagined, what is gone, grown back](docs/steps.jpg)

1. **Find the leaves.** The paper's colour is worked out across the whole photo, so uneven light and shadows are not taken for leaf. Stalks are trimmed and leaves that touch are separated.
2. **Picture the whole leaf.** A small neural network, trained from scratch for this project on a laptop, looks at the remains from eight directions and marks where leaf used to be.
3. **Ask a second network if the damage is heavy.** One is careful. The other also imagines missing ends, but sometimes invents a lobe. It takes over when the first one sees more than 20 percent gone.
4. **Measure.** Eaten area divided by whole area.
5. **Grow it back.** The program finds the line along which the leaf mirrors itself and copies the surface across, matched to the light.

## Repeat the tests

```
pip install -r requirements-training.txt
pytest
python -m evaluation.score shapes      # true outlines
python -m evaluation.score photos      # start to finish
```

The test pictures are the [UCI Leaf dataset](https://archive.ics.uci.edu/dataset/288/leaf), unpacked into `.cache/uci/x`. The pretend insects used for testing (`evaluation/chew.py`) are different from the ones used for training (`training/bites.py`).

To train again, see `training/`. The careful network (`near.onnx`) came from an earlier version of that code, with fewer leaves and smaller bites, so training it again will not give exactly the same network.

## Credits

- **Training leaves:** [Flavia](https://flavia.sourceforge.net/) (Wu and others, 2007) and [One-hundred plant species leaves](https://archive.ics.uci.edu/dataset/241/one+hundred+plant+species+leaves+data+set) (Mallah, Cope and Orwell, CC BY 4.0).
- **Test leaves:** [Leaf](https://archive.ics.uci.edu/dataset/288/leaf) (Silva and Marçal, CC BY 4.0). The "Eaten by the computer" example is one of them, changed by the test program. It was picked because its error is typical, not because it is the best.
- **Bee-cut leaves:** [photo by Bored Botanist](https://commons.wikimedia.org/wiki/File:Leaf_cutter_bee_holes_in_leaves.jpg), Wikimedia Commons, CC0.
- **Font:** Bricolage Grotesque (SIL Open Font License).
- **Code:** MIT.
