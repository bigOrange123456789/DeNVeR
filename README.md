# PIAD: Prior-Internalized Adaptive Decomposition of Motion-Semantic Layers in X-ray Coronary Angiography Videos (AAAI 2027)

<!-- [**📖 Paper**]((https://ieeexplore.ieee.org/document/11488688)) -->

Shuang Liang<sup>1</sup> Zhicheng Liu<sup>1</sup> Chunyi Yang<sup>1</sup> Tianliang Yao<sup>2</sup> Yu Wang<sup>1</sup> Peng Qi<sup>2,3✉</sup>


<sup>1</sup>School of Computer Science and Technology, Tongji University, Shanghai 200092, China; &emsp; 

<sup>2</sup>Department of Control Science and Engineering, College of Electronics and Information Engineering, and the Shanghai Institute of Intelligent Science and Technology, Tongji University, Shanghai 200092, China; &emsp; 

<sup>3</sup>State Key Laboratory of Cardiovascular Diseases and Medical Innovation Center, Shanghai East Hospital, School of Medicine, Tongji University 200092, Shanghai, China. &emsp; 


<sup>✉</sup> Corresponding Author. 

In this paper, we propose Prior-Internalized Adaptive Decomposition (PIAD), which first factorizes XCA dynamics into rigid, soft, and fluid components through Rigid–Soft–Fluid decomposition (RSF), aligning the decomposition with the underlying physical processes.
## Usage

#### 1. Download video dataset and the parameters of the segmentation model.

(1) Dataset
Video dataset can be down from here. [[xca_dataset.zip](https://pan.xunlei.com/s/VP7tq5Vf2n6K6zbeJJ3tLRdEA1?pwd=mc7k)].   
For detailed information on this dataset, please refer to the [[Denver](https://ieeexplore.ieee.org/abstract/document/11094108)] paper.

(2) Segmentation model
The parameters of the segmentation model can be down from here. [[models_config.zip](https://pan.xunlei.com/s/VP7tpzfzd75aqaRkhc1fJEtWA1?pwd=er5v)].  
The detailed information of this segmentation model can be found in the [[SSCVS](https://ieeexplore.ieee.org/abstract/document/11488688)] paper. 

(3) Decompression
The downloaded files "xca_dataset.zip" and "models_config.zip" should be placed in the path "./../DeNVeR_in" and decompressed.

#### 2. Create a conda environment and activate it

The graphics card model used in this project is RTX 3090 and supports multiple graphics cards in parallel.
```bash
conda create --file environment.yml
source activate denver
```

#### 3. Start the video decomposition program

<!-- (1)Experiment based on PIAD method: -->
```bash
python -m nir.inference
```


<!-- (2)Ablation experiment:
```bash
?????
``` -->


#### 4. Evaluation scripts

```bash
python -m analysis.ana3
```
<!-- python test.py -->

<!-- #### 5. My experimental results

[[Xunlei Drive](????)].    -->


## Future Work

-PIAD will be continuously updated.

## Contact

Thanks for your attention!
If you have any suggestion or question, you can leave a message here or contact us directly:
- 2814255951@qq.com
- 2411497@tongji.edu.cn

<!-- ## 📜Citation
If you find this work helpful for your project, please consider citing our paper.
```
???? -->

```

<!-- This is our paper:
["PIAD: Prior-Internalized Adaptive Decomposition of Motion-Semantic Layers in X-ray Coronary Angiography Videos", Accepted by AAAI 2027](????) -->

This is our baseline work:
["Denver: Deformable neural vessel representations for unsupervised video vessel segmentation", Accepted by CVPR 2025](https://ieeexplore.ieee.org/abstract/document/11094108)

