## [Try SPOTS in your browser ↗](https://joonhyung-lee.github.io/spots/demo/)

We refactored the placement scoring code and added an interactive **MuJoCo** demo. Choose a scene and press **Simulate** to test up to eight placements at once. No installation or API key is required.

Each translucent object shows an independent trial. Darker outlines indicate higher placement density at release. Click a scene name to try it.

<table>
  <tr>
    <td align="center" width="33%"><img src="https://raw.githubusercontent.com/joonhyung-lee/spots/main/demo/placement/gallery/0.gif" alt="Simulated placements in White rack" width="100%"><br><a href="https://joonhyung-lee.github.io/spots/demo/?scene=0">White rack</a></td>
    <td align="center" width="33%"><img src="https://raw.githubusercontent.com/joonhyung-lee/spots/main/demo/placement/gallery/1.gif" alt="Simulated placements in Black rack" width="100%"><br><a href="https://joonhyung-lee.github.io/spots/demo/?scene=1">Black rack</a></td>
    <td align="center" width="33%"><img src="https://raw.githubusercontent.com/joonhyung-lee/spots/main/demo/placement/gallery/2.gif" alt="Simulated placements in Small rack" width="100%"><br><a href="https://joonhyung-lee.github.io/spots/demo/?scene=2">Small rack</a></td>
  </tr>
  <tr>
    <td align="center" width="33%"><img src="https://raw.githubusercontent.com/joonhyung-lee/spots/main/demo/placement/gallery/3.gif" alt="Simulated placements in Bookshelf" width="100%"><br><a href="https://joonhyung-lee.github.io/spots/demo/?scene=3">Bookshelf</a></td>
    <td align="center" width="33%"><img src="https://raw.githubusercontent.com/joonhyung-lee/spots/main/demo/placement/gallery/4.gif" alt="Simulated placements in Dense bookshelf" width="100%"><br><a href="https://joonhyung-lee.github.io/spots/demo/?scene=4">Dense bookshelf</a></td>
    <td align="center" width="33%"><img src="https://raw.githubusercontent.com/joonhyung-lee/spots/main/demo/placement/gallery/5.gif" alt="Simulated placements in Small bookshelf" width="100%"><br><a href="https://joonhyung-lee.github.io/spots/demo/?scene=5">Small bookshelf</a></td>
  </tr>
  <tr>
    <td align="center" width="33%"><img src="https://raw.githubusercontent.com/joonhyung-lee/spots/main/demo/placement/gallery/6.gif" alt="Simulated placements in Books by genre" width="100%"><br><a href="https://joonhyung-lee.github.io/spots/demo/?scene=6">Books by genre</a></td>
    <td align="center" width="33%"><img src="https://raw.githubusercontent.com/joonhyung-lee/spots/main/demo/placement/gallery/7.gif" alt="Simulated placements in Books and glass" width="100%"><br><a href="https://joonhyung-lee.github.io/spots/demo/?scene=7">Books and glass</a></td>
    <td align="center" width="33%"><img src="https://raw.githubusercontent.com/joonhyung-lee/spots/main/demo/placement/gallery/8.gif" alt="Simulated placements in Category shelf" width="100%"><br><a href="https://joonhyung-lee.github.io/spots/demo/?scene=8">Category shelf</a></td>
  </tr>
  <tr>
    <td align="center" width="33%"><img src="https://raw.githubusercontent.com/joonhyung-lee/spots/main/demo/placement/gallery/9.gif" alt="Simulated placements in Category trays" width="100%"><br><a href="https://joonhyung-lee.github.io/spots/demo/?scene=9">Category trays</a></td>
    <td align="center" width="33%"><img src="https://raw.githubusercontent.com/joonhyung-lee/spots/main/demo/placement/gallery/10.gif" alt="Simulated placements in Fruit" width="100%"><br><a href="https://joonhyung-lee.github.io/spots/demo/?scene=10">Fruit</a></td>
    <td align="center" width="33%"><img src="https://raw.githubusercontent.com/joonhyung-lee/spots/main/demo/placement/gallery/11.gif" alt="Simulated placements in Can and trays" width="100%"><br><a href="https://joonhyung-lee.github.io/spots/demo/?scene=11">Can and trays</a></td>
  </tr>
</table>

The browser simulates free releases from recorded candidates and local variants. It uses precomputed density maps and runs physics on your device. [How it works and what the demo covers](demo/placement/README.md)

---

<div align="center">

<h1 align="center">SPOTS: Stable Placement of Objects with Reasoning in Semi-Autonomous Teleoperation Systems</h1>
<h2 align="center">ICRA 2024</h2>

[Joonhyung Lee](https://joonhyung-lee.github.io/)<sup>1</sup>, [Sangbeom Park](https://github.com/park-sangbeom)<sup>1</sup>, [Jeongeun Park](https://sites.google.com/view/cv-jeongeunpark-korea)<sup>1</sup>, [Kyungjae Lee](https://sites.google.com/view/railab)<sup>2</sup>, [Sungjoon Choi](https://sites.google.com/view/sungjoon-choi/home)<sup>1</sup>

<sup>1</sup>Korea University, <sup>2</sup>Chungang University

### [[`Project Page`](https://joonhyung-lee.github.io/spots/)] [[`Paper`](https://arxiv.org/abs/2309.13937)] [[`Code`](https://github.com/joonhyung-lee/spots)] [[`Video`](https://youtu.be/VMKTP8b7vdM?si=O75epjfK8QFqq-a2)]

</div>

## 📃 Abstract

Pick-and-place is one of the fundamental tasks in robotics research. However, the attention has been mostly focused on the “pick” task, leaving the “place” task relatively unexplored. In this paper, we address the problem of placing objects in the context of a teleoperation framework. Particularly, we focus on two aspects of the place task: stability robustness and contextual reasonableness of object placements. Our proposed method combines simulation-driven physical stability verification via real-to-sim and the semantic reasoning capability of large language models. In other words, given place context information (e.g., user preferences, object to place, and current scene information), our proposed method outputs a probability distribution over the possible placement candidates, considering the robustness and reasonableness of the place task. Our proposed method is extensively evaluated in two simulation and one real world environments and we show that our method can greatly increase the physical plausibility of the placement as well as contextual soundness while considering user preferences.

## News

We are happy to announce that **SPOTS** has been accepted to **ICRA2024**! 😆🎉🎉
[Run the placement demo in your browser](https://joonhyung-lee.github.io/spots/demo/).

## Overview

Official Implementation of the paper ***SPOTS: Stable Placement of Objects with Reasoning in Semi-Autonomous Teleoperation Systems***

![fig_overview](https://github.com/joonhyung-lee/spots/raw/github-page/assets/images/fig_overview.png)

# Simulation

### Placement density in 3D

Open [the comparison](demo/placement/index.html) locally or run
`python -m demo.placement.viewer` for an interactive mjlab + Viser view.
See [viewer setup and data sources](demo/placement/README.md) for the separate viewer environment.

[![Placement density over the white rack](demo/placement/renders/Focus-map.webp)](demo/placement/README.md)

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
- [office_bookshelf_genre.ipynb](https://github.com/joonhyung-lee/spots/blob/main/demo/scene/office_bookshelf/office_bookshelf_genre_method.ipynb)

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
