<div align="center">

<h1 align="center">SPOTS: Stable Placement of Objects with Reasoning in Semi-Autonomous Teleoperation Systems</h1>
<h2 align="center">ICRA 2024</h2>

[Joonhyung Lee](https://joonhyung-lee.github.io/)<sup>1</sup>, [Sangbeom Park](https://github.com/park-sangbeom)<sup>1</sup>, [Jeongeun Park](https://sites.google.com/view/cv-jeongeunpark-korea)<sup>1</sup>, [Kyungjae Lee](https://sites.google.com/view/railab)<sup>2</sup>, [Sungjoon Choi](https://sites.google.com/view/sungjoon-choi/home)<sup>1</sup>

<sup>1</sup>Korea University, <sup>2</sup>Chungang University

### [[`Project Page`](https://joonhyung-lee.github.io/spots/)] [[`Paper`](https://arxiv.org/abs/2309.13937)] [[`Video`](https://youtu.be/VMKTP8b7vdM?si=O75epjfK8QFqq-a2)]

</div>

## Quick Starts

Run from the repository root with [uv](https://docs.astral.sh/uv/). Viser opens in your browser. No API key is required.

```sh
uv sync
uv run spots.py white-rack
```

Select a scene to open the interactive demo.

| [![White Rack video](demo/placement/gallery/0.gif)](https://joonhyung-lee.github.io/spots/?scene=0#interactive-demo)<br>[White Rack](https://joonhyung-lee.github.io/spots/?scene=0#interactive-demo)<br>`uv run spots.py white-rack` | [![Black Rack video](demo/placement/gallery/1.gif)](https://joonhyung-lee.github.io/spots/?scene=1#interactive-demo)<br>[Black Rack](https://joonhyung-lee.github.io/spots/?scene=1#interactive-demo)<br>`uv run spots.py black-rack` | [![Small Rack video](demo/placement/gallery/2.gif)](https://joonhyung-lee.github.io/spots/?scene=2#interactive-demo)<br>[Small Rack](https://joonhyung-lee.github.io/spots/?scene=2#interactive-demo)<br>`uv run spots.py small-rack` |
| :---: | :---: | :---: |
| [![Bookshelf video](demo/placement/gallery/3.gif)](https://joonhyung-lee.github.io/spots/?scene=3#interactive-demo)<br>[Bookshelf](https://joonhyung-lee.github.io/spots/?scene=3#interactive-demo)<br>`uv run spots.py bookshelf` | [![Dense Bookshelf video](demo/placement/gallery/4.gif)](https://joonhyung-lee.github.io/spots/?scene=4#interactive-demo)<br>[Dense Bookshelf](https://joonhyung-lee.github.io/spots/?scene=4#interactive-demo)<br>`uv run spots.py dense-bookshelf` | [![Small Bookshelf video](demo/placement/gallery/5.gif)](https://joonhyung-lee.github.io/spots/?scene=5#interactive-demo)<br>[Small Bookshelf](https://joonhyung-lee.github.io/spots/?scene=5#interactive-demo)<br>`uv run spots.py small-bookshelf` |
| [![Books by Genre video](demo/placement/gallery/6.gif)](https://joonhyung-lee.github.io/spots/?scene=6#interactive-demo)<br>[Books by Genre](https://joonhyung-lee.github.io/spots/?scene=6#interactive-demo)<br>`uv run spots.py books-by-genre` | [![Books and Glass video](demo/placement/gallery/7.gif)](https://joonhyung-lee.github.io/spots/?scene=7#interactive-demo)<br>[Books and Glass](https://joonhyung-lee.github.io/spots/?scene=7#interactive-demo)<br>`uv run spots.py books-and-glass` | [![Category Shelf video](demo/placement/gallery/8.gif)](https://joonhyung-lee.github.io/spots/?scene=8#interactive-demo)<br>[Category Shelf](https://joonhyung-lee.github.io/spots/?scene=8#interactive-demo)<br>`uv run spots.py category-shelf` |
| [![Category Trays video](demo/placement/gallery/9.gif)](https://joonhyung-lee.github.io/spots/?scene=9#interactive-demo)<br>[Category Trays](https://joonhyung-lee.github.io/spots/?scene=9#interactive-demo)<br>`uv run spots.py category-trays` | [![Fruit video](demo/placement/gallery/10.gif)](https://joonhyung-lee.github.io/spots/?scene=10#interactive-demo)<br>[Fruit](https://joonhyung-lee.github.io/spots/?scene=10#interactive-demo)<br>`uv run spots.py fruit` | [![Can and Trays video](demo/placement/gallery/11.gif)](https://joonhyung-lee.github.io/spots/?scene=11#interactive-demo)<br>[Can and Trays](https://joonhyung-lee.github.io/spots/?scene=11#interactive-demo)<br>`uv run spots.py can-and-trays` |

### Placement density in 3D

Explore [placement scores](demo/placement/README.md#white-rack-scoring-example) and compare MuJoCo rollouts in Viser.

```sh
uv run python -m demo.placement.viewer
```

## [Try SPOTS in your browser ↗](https://joonhyung-lee.github.io/spots/#interactive-demo)

Press **Play** to compare motions. Select a score to isolate one candidate.

## Abstract

SPOTS helps teleoperators choose where to place an object. It combines physical stability estimates from real-to-sim rollouts with language-based reasoning about the scene and the user's preferences. We evaluated the method in two simulated environments and one real-world setting.

[Scene models](asset/) | [Research notebooks](demo/scene/) | [Reproduction guide](demo/placement/README.md)

### Dish Rack Scene
<p float="left">
    <img src="https://raw.githubusercontent.com/joonhyung-lee/spots/main/asset/videos/scene-kitchen-white.gif" width="32%" alt="Small Gap Dish Rack"/>
    <img src="https://raw.githubusercontent.com/joonhyung-lee/spots/main/asset/videos/scene-kitchen-black.gif" width="32%" alt="Medium Gap Dish Rack"/>
    <img src="https://raw.githubusercontent.com/joonhyung-lee/spots/main/asset/videos/scene-kitchen-small.gif" width="32%" alt="Large Gap Dish Rack"/>
</p>

### Bookshelf Scene
<p float="left">
    <img src="https://raw.githubusercontent.com/joonhyung-lee/spots/main/asset/videos/scene-bookshelf-two-tiered.gif" width="49%" alt="Two-Tiered Bookshelf"/>
    <img src="https://raw.githubusercontent.com/joonhyung-lee/spots/main/asset/videos/scene-bookshelf-three-tiered.gif" width="49%" alt="Three-Tiered Bookshelf"/>
</p>

### Category Scene
<p align="center">
    <img src="https://raw.githubusercontent.com/joonhyung-lee/spots/main/asset/videos/scene-shelf-three-tiered.gif" width="80%" alt="Category"/>
</p>

# Code Explanation

> ⚠️ **Note**: Before starting, you need to add your OpenAI API key in `/key/my_key.txt`. This is required for the receptacle reasoning process.

We have 3 Scenarios in this repository. Each scene consists of MJCF (MuJoCo XML) files for environment configuration and Jupyter notebooks for execution.

### A) Dish Rack Scene
The task is **To place the dish into a dish-rack**. There are three types of dish-racks available.

**Environment Files (MJCF)**:
- [scene_kitchen_dish_rack_black.xml](https://github.com/joonhyung-lee/spots/blob/main/asset/scene_kitchen_dish_rack_black.xml)
- [scene_kitchen_dish_rack_white.xml](https://github.com/joonhyung-lee/spots/blob/main/asset/scene_kitchen_dish_rack_white.xml)
- [scene_kitchen_dish_rack_small.xml](https://github.com/joonhyung-lee/spots/blob/main/asset/scene_kitchen_dish_rack_small.xml)

**Execution Files (Jupyter Notebooks)**:
You can find the execution code [here](https://github.com/joonhyung-lee/spots/tree/main/demo/scene/kitchen_with_dish):
- [Black-dish-rack.ipynb](https://github.com/joonhyung-lee/spots/blob/main/demo/scene/kitchen_with_dish/kitchen_rack_black_method.ipynb)
- [White-dish-rack.ipynb](https://github.com/joonhyung-lee/spots/blob/main/demo/scene/kitchen_with_dish/kitchen_rack_white_method.ipynb)
- [Small-dish-rack.ipynb](https://github.com/joonhyung-lee/spots/blob/main/demo/scene/kitchen_with_dish/kitchen_rack_small_method.ipynb)

### B) Bookshelf Scene
The task is **To place the book into a bookshelf**.

**Environment File (MJCF)**:
- [scene_office_bookshelf.xml](https://github.com/joonhyung-lee/spots/blob/main/asset/scene_office_bookshelf_small.xml)
- [scene_office_bookshelf_genre.xml](https://github.com/joonhyung-lee/spots/blob/main/asset/scene_office_bookshelf.xml)

**Execution File (Jupyter Notebook)**:
You can find the execution code [here](https://github.com/joonhyung-lee/spots/tree/main/demo/scene/office_bookshelf):
- [office_bookshelf.ipynb](https://github.com/joonhyung-lee/spots/blob/main/demo/scene/office_bookshelf/office_bookshelf_dense_method.ipynb)
- [office_bookshelf_genre.ipynb](https://github.com/joonhyung-lee/spots/blob/main/demo/scene/office_bookshelf/office_bookshelf_genre.ipynb)

### C) Category Scene
The task is **To place the object into a shelf**.

**Environment File (MJCF)**:
- [scene_category.xml](https://github.com/joonhyung-lee/spots/blob/main/asset/scene_realworld_w_shelf_category_ver2.xml)

**Execution File (Jupyter Notebook)**:
You can find the execution code [here](https://github.com/joonhyung-lee/spots/blob/main/demo/scene/realworld_v2/category_w_shelf.ipynb):
- [cateogry.ipynb](https://github.com/joonhyung-lee/spots/blob/main/demo/scene/realworld_v2/category_w_shelf.ipynb)

### Utility Code
- [mujoco_parser.py](https://github.com/joonhyung-lee/spots/blob/main/utils/mujoco_parser.py): Contains all functions related to the MuJoCo engine
- [util.py](https://github.com/joonhyung-lee/spots/blob/main/utils/util.py): Contains helper functions and utilities

## Citation

If you find SPOTS helpful or interesting, we’d appreciate a citation.

```bibtex
@inproceedings{lee2024spots,
  title={{SPOTS}: Stable Placement of Objects with Reasoning in Semi-Autonomous Teleoperation Systems},
  author={Lee, Joonhyung and Park, Sangbeom and Park, Jeongeun and Lee, Kyungjae and Choi, Sungjoon},
  booktitle={2024 IEEE International Conference on Robotics and Automation (ICRA)},
  pages={17786--17792},
  year={2024},
  doi={10.1109/ICRA57147.2024.10611613}
}
```
