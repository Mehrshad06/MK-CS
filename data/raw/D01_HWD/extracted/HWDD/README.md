### Usage and Description

This dataset is intended to be used to train or test computer vision models in detecting defects of welding seams using conventional camera images (Not HDR, Radiography or X-Ray images), it is meant as an quick and cheap alternative of visual inspection using readily available tools (like a smartphone).

This dataset consists of frames extracted from video recordings and photographs of industrial welding seams. The dataset includes weld images of ST37 carbon steel, Hardox 450 wear-resistant steel, and aluminum, produced using Metal Inert Gas (MIG), Metal Active Gas (MAG), and Submerged Arc Welding (SAW) processes. Each image is annotated using the YOLO annotation format. The dataset includes the following classes of welding seam defects, ordered by class IDs from 0 to 2.

This dataset is roughly distributed to 79.32% train, 15.30% valid, and 5.38% test. You may inspect the images with bounding boxes on the 'preview' directory.

#### Defect Classes:

1. Class 0: Surface Defects

   * **Spatter**: Small droplets of molten metal expelled from the weld pool, which solidify on the surface of the workpiece.
   * **Arc Strikes**: Localized melting or surface damage caused by the welding arc striking the workpiece outside the intended weld area.
   * **Burrs**: Sharp edges or projections remaining on the weld after processing.
   * **Scratches**: Surface damage caused by mechanical means after welding.
2. Class 1: Structural Defects

   * **Crater Cracks**: Depressions at the end of a weld bead that can be points of weakness.
   * **Microcracks**: Very small, often barely visible cracks in or around the weld seam
   * **Cracks**: Fractures or discontinuities occurring within the weld metal or heat-affected zone, potentially compromising the structural integrity of the welded joint.
   * **Blisters**: Raised areas on the weld surface caused by trapped gas.
   * **Porosity**: Small holes in the weld metal formed by trapped gas during solidification.
   * **Micro Pores**: Extremely small gas-induced cavities within or on the surface of the weld metal, often difficult to detect with the naked eye.
   * **Burn-Through**: Excessive penetration of the weld metal, resulting in holes in the base metal.
   * **Inclusions**: Foreign materials, such as slag or tungsten, trapped within the weld metal.
   * \*\*Skip Weld: Discontinuous or missing sections along a weld seam where the intended weld bead has not been deposited, resulting in gaps in the welded joint
   * **Inadequate Weld Leg** Weld leg length significantly smaller than the specified design or standard requirement.
3. Class 2: Geometry Defects

   * **Undercut**: Grooves melted into the base metal adjacent to the weld toe or root that are left unfilled by weld metal.
   * **Overlap**: Weld metal that flows over the base metal surface without bonding.
   * **Surface Irregularities**: Roughness or unevenness on the weld surface caused by improper welding technique.
   * **Concavity/Sinking**: Depressions or concave areas in the weld surface.
   * **Irregular Bead Profile**: Uneven weld bead shape or height.
   * **Inadequate Weld Leg** Weld leg length slightly smaller than the specified design or standard requirement.



#### Dataset Source

This dataset was a modified version of this dataset:
https://universe.roboflow.com/welding-2bplp/weld-quality-inspection-rei9l/dataset/9
uploaded by Sukma Adhi Wijaya

