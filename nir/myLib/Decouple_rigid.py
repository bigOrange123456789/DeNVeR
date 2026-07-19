import os
import numpy as np
from itertools import chain
from PIL import Image
import torch
from torch.utils.data import DataLoader
import torchvision.transforms as T
import re
import torch.nn as nn
import itertools
import math

from free_cos.main import mainFreeCOS
from eval.eval import Evaluate

from nir.model import Siren
from nir.util import get_mgrid, jacobian, hessian, hessian_vectorized
from nir.util import Dataset,ToTensor

from nir.myLib.Decouple import Decouple
from nir.myLib.mySave import check,save2img,save0
#####################################################################
from nir.myLib.Layer import Layer,Layer2,Tex2D,Layer_video, Layer_rigid

#####################################################################

# outpath = './nir/data/removeRigid_27'
# EpochNum = 6000 #5000 #3000

import torch
import gc
def memoryOpt():
    # 清空未使用的缓存
    torch.cuda.empty_cache()
    gc.collect()

    # 如果还在报错，强制同步并查看实际占用
    torch.cuda.synchronize()
    # print(f"当前已分配: {torch.cuda.memory_allocated() / 1024 ** 3:.2f} GB",f"缓存占用: {torch.cuda.memory_reserved() / 1024 ** 3:.2f} GB")
#########################################################################

from nir.myLib.VideoFitting import VideoFitting

weight_target = [0.25,100,400] #RSF #信息量比例的目标
weight_init = [10, 0.1, 10] #RSF
import torch
import numpy as np

from nir.myLib.GradientMonitor import GradientMonitor
from nir.myLib.mySave import getPath_csv, create_csv, write_csv

class Decouple_rigid(nn.Module):
    def undateXY(self, xyt, blurriness=4): #用于低分辨率的学习
        # k = blurriness*510+1 #k0=0分辨率不变，k0=1完全模糊
        k = blurriness
        x = xyt[:,0] # 0,512 =>[511, 2]
        y = xyt[:,1] # 0,512
        t = xyt[:,2]  
        eps = k * 2/511 #将[-1,+1]的区间等分为了511块 所以k的值为[1,2,...511] 0->1,1->511
        x_new = torch.round((x+1) / eps) * eps - 1
        y_new = torch.round((y+1) / eps) * eps - 1
        return torch.stack([x_new, y_new, t], dim=1)
   
    def log(self,x): #x中的全部元素均不能为负数
        import math
        e = math.e # 获取自然数 e 的值
        eps = e ** -101
        # return x
        # eps = 1e-10 #torch.finfo(torch.float64).eps
        return -1.*torch.log(x+eps) # return -1.*torch.log(x.abs()+eps)
    
    def _updateMask(self, step):
        if not self.dynamicVesselMask:
            return
        def save1(o_scene, tag):
            if o_scene==None or len(o_scene)==0: return
            o_scene[o_scene>1]=1#添加这个操作来去除黑点，否则超过上限后颜色值会变为黑色
            o_scene = o_scene.cpu().detach().numpy()
            o_scene = (o_scene * 255).astype(np.uint8)
            save2img(o_scene[:, :, :, 0], os.path.join(self.updateMaskConfig["outpath"], tag))
        if self.NUM_rigid<=0:
            print("ERR:没有刚体")
            exit(0)
            return False
        step0 = step-self.dynamicVesselMask["startStep"]#["startEpoch"]
        if step0>=0 and ((step0%self.dynamicVesselMask['intervalStep'])==0):#['intervalEpoch'])==0):
            orig = self.v.video.clone()
            orig = orig.permute(0, 2, 3, 1).detach()
            video_pre, layers, p = self.getVideo(1)#使用局部形变
            self.result={
                "video_pre":video_pre, 
                "layers":layers, 
                "p":p
            }
            rigid_non1 = orig.cuda() / (p["o_rigid_all"].abs() + 10 ** -10)
            # 将去噪结果存入 tag+rigid.non1
            save1(rigid_non1, self.updateMaskConfig["tag"]) 
            # 更新分割图
            mainFreeCOS_sim=self.updateMaskConfig['mainFreeCOS_sim']
            mainFreeCOS_sim(
                None,#self.updateMaskConfig['paramPath'],
                self.updateMaskConfig["pathInNew"],#tag+rigid.non1
                self.updateMaskConfig['maskPath'],
                Segment_model=self.updateMaskConfig["Segment_model"]
            )
            print("完成了分割测试")
            
            # 使用原来的mask路径重新加载
            self.v.reload_mask()  
            
            # 重新获取DataLoader中的数据
            videoloader = DataLoader(self.v, batch_size=1, pin_memory=True, num_workers=0)
            _,_,_, mask, _,_,_ = next(iter(videoloader))#_,_, mask = next(iter(videoloader))
            mask = mask[0].cuda() #model_input, ground_truth, mask = model_input[0].cuda(), ground_truth[0].cuda(), mask[0].cuda()
            # ground_truth = ground_truth[:, 0:1]  # 将RGB图像转换为灰度图

            self.mask=mask

        return True

    def __init__(self, path, inpath_custom=None, videoId=None, testName=None, hidden_features=128, useSmooth=False, openLocalDeform=False, 
                 useDIP=False,
                 weight_smooth=1, weight_concise=0.0001, weight_component=1, weight_softFade=0,
                #  stillness=False, #废弃
                 stillnessFristLayer=True,
                 NUM_soft=0, NUM_rigid=2, NUM_fluid=0,
                 useMask=False, openReconLoss_rigid=False,
                 lossType=1,
                 lossFunType=None,
                 maskPath=None,
                 interval=1.0,#计算平滑损失时的偏导数计算中的步长
                #  useMatrix=True,#整体运动最好不直接用矩阵，矩阵优化的分析较为复杂
                configRigid=None,
                configRigids={},
                configSofts={},
                configFluids={},
                adaptiveFrameNumMode=0,
                use_dynamicFeatureMask=False, # 使用自适应特征向量遮挡后,不要同时在一个图层使用整体运动和局部运动
                init_dynamicFeatureMask={"R":[0,1],"S":[1,1],"F":[1,1]},
                getFeatureMask=None,
                quickUpdate_dynamicFeatureMask=False,
                dynamicVesselMask=False,
                updateMaskConfig=None, #dynamicVesselMask不为False的时候才启用
                reconFlow=False,
                UncertainLearning={"use":False},
                motionSuperposition=True,
                SN_J=False,#是否使用多level的联合训练
                SN_D=False,#是否使用多level的自适应训练
                SN_D_config=None,
                 ):
        super().__init__()
        self.result = None
        self.softHasSelfGlobal = configSofts["layer"]["useGlobal"]
        self.dynamicVesselMask = dynamicVesselMask
        self.updateMaskConfig = updateMaskConfig
        self.use_dynamicFeatureMask = use_dynamicFeatureMask
        self.UncertainLearning=UncertainLearning
        self.use_UncertainLearning=UncertainLearning["use"]
        self.motionSuperposition=motionSuperposition

        self.init_dynamicFeatureMask = init_dynamicFeatureMask
        self.quickUpdate_dynamicFeatureMask=quickUpdate_dynamicFeatureMask
        self.maskPath = maskPath
        self.useDIP=useDIP
        self.SN_J=SN_J
        self.SN_D=SN_D
        self.SN_D_config=SN_D_config

        self.v = VideoFitting(
            path, # ../DeNVeR_in/xca_dataset\CVAI-1253\images\CVAI-1253LAO0_CAU29
            path_custom = inpath_custom,
            videoId = videoId,
            useMask = useMask,#True
            maskPath = maskPath,#log_26/xca_dataset\CVAI-1253\decouple\CVAI-1253LAO0_CAU29\A26-01.orig_mask
            reconFlow = reconFlow,
            )
        # print("num_frames:",v.num_frames)
        if adaptiveFrameNumMode==1:
            # configRigids["configRigid"]
            # configRigids["layer"]['hidden_features_map']
            configSofts["layer"]["hidden_features_map"]
            configSofts["layer"]["hidden_features_global"]
            configSofts["layer"]["hidden_features_local"]

        videoloader = DataLoader(self.v, batch_size=1, pin_memory=True, num_workers=0)
        model_input, pixels, pixels_dif, mask, model_input_vessel, ground_truth_vessel, mask_vessel = next(iter(videoloader)) # 坐标、灰度、分割结果 coords, pixels, self.mask
        model_input, pixels, pixels_dif, mask = model_input[0].cuda(), pixels[0].cuda(), pixels_dif[0].cuda(), mask[0].cuda()
        model_input_vessel, ground_truth_vessel, mask_vessel = model_input_vessel[0].cuda(), ground_truth_vessel[0].cuda(), mask_vessel[0].cuda()
        ground_truth = pixels #pixels[:, 0:1]  # 将RGB图像转换为灰度图
        self.pixels = pixels
        self.pixels_dif = pixels_dif
        ground_truth_vessel = ground_truth_vessel[:, 0:1]
        if False:
            print("gt_illu_max",torch.max(ground_truth))
            print("gt_illu_min",torch.min(ground_truth))
            ground_truth = self.log(ground_truth)
            print("gt_dis_max", torch.max(ground_truth))
            print("gt_dis_min", torch.min(ground_truth))
        self.model_input=model_input
        self.ground_truth=ground_truth
        self.mask=mask
        self.model_input_vessel=model_input_vessel
        self.ground_truth_vessel=ground_truth_vessel
        self.mask_vessel=mask_vessel
        self.useSmooth=useSmooth#一个布尔参数，用来决定本次测试是否使用基于雅可比矩阵的平滑损失函数
        self.openLocalDeform=openLocalDeform
        self.weight_smooth=weight_smooth
        self.weight_concise=weight_concise
        self.weight_component=weight_component
        self.weight_softFade=weight_softFade
        # self.stillness=stillness #是否静止不动 #废弃
        self.openReconLoss_rigid=openReconLoss_rigid#是否使用刚体自身的重构损失(只优化刚体层、不影响软体层,无MASK)
        self.lossType=lossType
        self.configFluids=configFluids
        if "loss_recon_all_type" in configRigids:
            print("废弃的冗余参数:loss_recon_all_type(现已替换为lossFunType[ra])")
        self.lossFunType=lossFunType
        # self.loss_recon_all_type=configRigids["loss_recon_all_type"]
        self.gradualImageLayers = configFluids["gradualImageLayers"] if "gradualImageLayers" in configFluids else None
        
        #######################################################################

        out_features = pixels.shape[1] 
        if self.use_UncertainLearning: out_features = out_features+1
        # 一、软体
        self.NUM_soft = NUM_soft#0#2 # 软体层的数据
        self.f_soft_list = []
        self.f_soft_mask_list = [] # 软体层的遮挡层
        self.useSoftMask = configSofts["useSoftMask"]
        for i in range(self.NUM_soft):
            # self.f_soft_list.append(Layer(useGlobal=False,hidden_features=hidden_features))
            # print("pixels", pixels.shape, pixels.shape[1])
            # print("pixels.shape",pixels.shape,pixels.shape[1])
            self.f_soft_list.append(Layer2(#第二版软体层代码添加了流体层的PE和渐进式featureMask功能
                # useGlobal=False, 
                # useLocal=configSofts["useLocal"],
                # hidden_features=512,
                config=configSofts["layer"],
                use_dynamicFeatureMask=use_dynamicFeatureMask,
                init_dynamicFeatureMask=init_dynamicFeatureMask["S"],
                getFeatureMask=getFeatureMask,
                deformationSize=3*(2/(self.v.video.size()[2] - 1)),
                out_features = out_features,# pixels.shape[1],
                UncertainLearning=UncertainLearning
                ))
            if self.useSoftMask:
                self.f_soft_mask_list.append(
                    Layer_video(configSofts["layerMask"])
                )
            # self.f_soft_list.append(Layer_rigid(
            #     useGlobal=False, 
            #     hidden_features=512,
            #     config=configSofts["layer"]
            #     ))
        # 二、刚体
        self.NUM_rigid = NUM_rigid#2#20 # 刚体层的数据
        self.f_rigid_list=[]
        for i in range(self.NUM_rigid):
            # self.f_rigid_list.append(Layer(useDeformation=True,hidden_features=512,deformationSize=1.5))
            if False: self.f_rigid_list.append(Layer(useLocal=False, hidden_features=512))
            if False: self.f_rigid_list.append(Layer_rigid(useLocal=False, hidden_features=128,useMatrix=False))
            # useLocal = True
            # if "useLocal" in configRigids:
            #     useLocal = configRigids["useLocal"]
            # self.f_rigid_list.append(Layer_rigid(
            #     useLocal=useLocal, 
            #     deformationSize=3*(2/(self.v.video.size()[2] - 1)),
            #     # hidden_features=128, 
            #     useMatrix=True,
            #     useSmooth=self.useSmooth,
            #     stillness=stillness,
            #     v=self.v,
            #     interval=interval,
            #     config=configRigid,
            #     use_dynamicFeatureMask=use_dynamicFeatureMask,
            # ))
            # print("type(configRigids[layer]) is list",type(configRigids["layer"]) is list ,type(configRigids["layer"]))
            self.f_rigid_list.append(Layer2(
                # config=configRigids["layer"],
                config=configRigids["layer"][i] if (type(configRigids["layer"]) is list) else configRigids["layer"],
                use_dynamicFeatureMask=use_dynamicFeatureMask,
                init_dynamicFeatureMask=init_dynamicFeatureMask["R"],
                getFeatureMask=getFeatureMask,
                deformationSize=3*(2/(self.v.video.size()[2] - 1)),
                # useMatrix=True,
                useSmooth=self.useSmooth,
                # stillness=stillness,#废弃
                v=self.v,
                interval=interval,
                out_features = out_features,# pixels.shape[1],
                UncertainLearning=UncertainLearning
            ))
        if self.NUM_rigid>0:
            self.f_rigid_list[0].stillness = stillnessFristLayer
            # useGlobal=True,useLocal=True,useMatrix=True,useDeformation=False
        # 三、流体
        self.NUM_fluid = NUM_fluid
        # if NUM_fluid>0:
        #     self.f2 = Layer_video(
        #         configFluids
        #     )
        self.f_fluid_list=[]
        for i in range(self.NUM_fluid):
            # self.f_fluid_list.append(Layer_video(configFluids))
            # configFluids["dynamicTex"]=True
            self.f_fluid_list.append(
                # Layer_video(configFluids)
                Layer2(#第二版软体层代码添加了流体层的PE和渐进式featureMask功能
                    # useGlobal=False, 
                    # useLocal=False,
                    config=configFluids["layer"],#configFluids,
                    use_dynamicFeatureMask=use_dynamicFeatureMask,#False,
                    init_dynamicFeatureMask=init_dynamicFeatureMask["F"],
                    getFeatureMask=getFeatureMask,
                    deformationSize=3*(2/(self.v.video.size()[2] - 1)),
                    out_features = out_features,# pixels.shape[1],
                    UncertainLearning=UncertainLearning
                )
            )
        if NUM_fluid>0:
            self.f2 = self.f_fluid_list[0]
            # print("流体神经网络：",self.f2)


        self.parameters=[
            # self.f2.parameters()
        ] #+ self.f_soft.parameters #+ self.f_rigid.parameters
        for i in range(self.NUM_rigid): #self.parameters = [self.f_2D.parameters()]
            self.parameters = self.parameters + self.f_rigid_list[i].parameters
        for i in range(self.NUM_soft):
            self.parameters = self.parameters + self.f_soft_list[i].parameters
            if self.useSoftMask:
                self.parameters = self.parameters + self.f_soft_mask_list[i].parameters
        # if NUM_fluid>0:
        #     # self.parameters = self.parameters + [self.f2.parameters()]
        #     self.parameters = self.parameters + self.f2.parameters
        for i in range(self.NUM_fluid):
            self.parameters = self.parameters + self.f_fluid_list[i].parameters

        self.saveLog=True
        if self.saveLog:
            self.csv_loss_path = getPath_csv() + '/' + str(testName) + '/' + 'train_loss_'+str(videoId)+'.csv'
            os.makedirs(getPath_csv() + '/' + str(testName), exist_ok=True)
            csv_head = [
                "epoch",
                "recon_all",
                "recon_mask",
                "recon_vessel",
                "concise",
                "component",
                # 'k_rigid_motion',# rigid0.kFeatureMask_motion.get(), # 
                # 'k_rigid_texture',# rigid0.kFeatureMask_texture.get(),# 
                # 'k_soft_motion',# soft0.kFeatureMask_motion.get(), # 
                # 'k_soft_texture',# soft0.kFeatureMask_texture.get(),# 
                # 'k_fluid_motion',# fluid0.kFeatureMask_motion.get(), # 
                # 'k_fluid_texture',# fluid0.kFeatureMask_texture.get(),# 
                ]
            if self.use_dynamicFeatureMask:
                for i in range(self.NUM_rigid):
                    csv_head.append('k_rigid_motion_'+str(i))
                    csv_head.append('k_rigid_texture_'+str(i))
                for i in range(self.NUM_soft):
                    csv_head.append('k_soft_motion_'+str(i))
                    csv_head.append('k_soft_texture_'+str(i))
                for i in range(self.NUM_fluid):
                    csv_head.append('k_fluid_texture_'+str(i))
            create_csv(self.csv_loss_path, csv_head)
        
    def getMoveDis(self, i):#获取第i层刚体的整体位移的积分
        N, C, H, W = self.v.video.size()  # 帧数、通道数、高度、宽度
        n = N//2
        t = torch.arange(n, dtype=torch.float32)/(2*N)-0.5
        xyt = torch.cat([torch.zeros(n, 2, dtype=torch.float32),
                         t.unsqueeze(-1) ], dim=-1)
        o_rigid0, p_rigid0 = self.f_rigid_list[i](xyt.cuda(),0)#stage=0 纹理学习，不分析局部位移
        h_global = p_rigid0["h_global"] #这几个点的全局位移
        h_global_x = h_global[:, 0]
        h_global_y = h_global[:, 1]
        return torch.std(h_global_x)+torch.std(h_global_y)
    
    def getMainRigidIndex(self):#获取全局形变最少的刚体层
        i=0
        s=10**10
        for i0 in range(self.NUM_rigid):
            s0 = self.getMoveDis(i0)
            if s0<s:
                s=s0
                i=i0
        return i 
    
    def forward(self,xyt,
                stage, #原本用于刚体的openLocalDeform参数，现已经废弃 
                step, epochs0, vesselMask=None, myVar=None): # soft, rigid, fluid
        if False: #降低坐标的分辨率，会让拟合结果产生锯齿
            xyt = self.undateXY(xyt, blurriness=8)
        # xyt = xyt_raw
        # print("type(xyt):",type(xyt))
        # print("xyt.shape:",xyt.shape)
        # print("xyt")
        # eps = 1/512 #1024 #512
        # x = xyt[:,0]
        # y = xyt[:,1]
        # t = xyt[:,2]
        # x_new = torch.trunc(x * eps) / eps
        # print(((x-x_new)**2).sum())
        # print("shape:", x.shape, y.shape, t.shape)
        # print("exit", 1, 2, 34, 5)
        # print("")
        printLog=[]
        def get_mixing_alpha_old(current_step=None, warmup_steps=None, i=None, total_layers=None):
            """
            基于线性渐进策略计算第i层的混合权重alpha_i。
            
            策略说明：
            - 每个层按照其深度顺序依次启动
            - 浅层(i小)先启动，深层(i大)后启动
            - 每个层在启动后，alpha从0线性增加到1
            
            Args:
                current_step (int): 当前训练步数
                warmup_steps (int): 总热身步数
                i (int): 当前神经网络层编号（从0开始）
                total_layers (int): 模型总层数（i的最大值加1）
                
            Returns:
                float: 混合权重alpha，介于0和1之间
            """
            if current_step is None or warmup_steps is None:
                return 1.0
            # 确保步数在合理范围内
            current_step = min(current_step, warmup_steps)
            
            # 如果总层数为0或1，所有层使用相同的启动时间
            if total_layers <= 1:
                # 单层或零层情况，直接线性增长
                if current_step >= warmup_steps:
                    return 1.0
                else:
                    return current_step / warmup_steps
            
            # 计算每层的启动间隔
            layer_interval = warmup_steps / total_layers
            
            # 计算当前层的启动步数
            layer_start_step = i * layer_interval
            
            # 如果当前步数还未达到该层的启动步数，完全禁用
            if current_step < layer_start_step:
                return 0.0
            
            # 如果当前步数超过热身阶段，完全启用
            if current_step >= warmup_steps:
                return 1.0
            
            # 计算该层已经启动的步数
            active_steps = current_step - layer_start_step
            
            # 计算该层的有效热身步数
            layer_effective_warmup = warmup_steps - layer_start_step
            
            # 线性增长：从0到1
            alpha = active_steps / layer_effective_warmup
            
            # 确保alpha在[0,1]范围内
            return max(0.0, min(1.0, alpha))
        
        def get_mixing_alpha(current_step=None, warmup_steps=None, i=None, total_layers=None):
            """
            基于离散三阶段策略计算第i层的混合权重alpha1和alpha2。
            
            策略说明：
            - 情况1：没训练之前该模块直接输出1，所以 alpha1=0、alpha2=0
            - 情况2：训练的时候全部计算梯度，所以alpha1=1、alpha2=0
            - 情况3：训练完成该层固定输出不计算梯度，所以alpha1=0、alpha2=1
            
            Args:
                current_step (int): 当前训练步数
                warmup_steps (int): 总热身步数（用于确定训练阶段）
                i (int): 当前神经网络层编号（从0开始）
                total_layers (int): 模型总层数（i的最大值加1）
                
            Returns:
                tuple: (alpha1, alpha2) - 需要计算梯度的比例和不用计算梯度的比例
            """
            if current_step is None or warmup_steps is None:
                return 0, 1
            # 确保步数在合理范围内
            current_step = min(current_step, warmup_steps)
            # 计算每个层的训练阶段长度
            stage_length = warmup_steps // total_layers if total_layers > 0 else warmup_steps
            
            # 计算当前层所处的阶段
            if stage_length == 0:
                # 如果阶段长度为0，则所有层同时处理
                if current_step == 0:
                    # 情况1：没训练之前
                    return 0, 0
                elif current_step < warmup_steps:
                    # 情况2：训练中
                    return 1, 0
                else:
                    # 情况3：训练完成
                    return 0, 1
            else:
                # 分层处理：每个层有自己的训练时间窗口
                layer_start = i * stage_length
                layer_end = (i + 1) * stage_length
                
                if current_step < layer_start:# 情况1：该层尚未开始训练
                    # return 0, 0
                    return 0.005, 0 # o_fluid0 , detach()
                elif layer_start <= current_step < layer_end:# 情况2：该层正在训练中
                    return 1, 0
                else: # 情况3：该层训练已完成
                    # return 0, 1 # o_fluid0 , detach()
                    return 0.005, 0.995 # o_fluid0 , detach()
                # if current_step < layer_start:# 情况1：该层尚未开始训练
                #     return 0, 0 # o_fluid0 , detach()
                # elif layer_start <= current_step < layer_end:# 情况2：该层正在训练中
                #     return 1, 0
                # else: # 情况3：该层训练已完成
                #     return 0.005, 0.995 # o_fluid0 , detach()
        
        mean_var = [] #self.use_UncertainLearning
        # 1.刚体
        o_rigid_all = 1
        o_rigid_list = []
        h_local_list = []
        h_global_list=[]
        h_global = torch.tensor(0.0)
        loss_smooth = torch.tensor(0.0)
        loss_conciseR = torch.tensor(0.0)
        loss_conciseR_full = torch.tensor(0.0)
        for i in range(self.NUM_rigid):
            # step = 2/(self.v.video.size()[0] - 1)
            # o_rigid0, p_rigid0 = self.f_rigid_list[i](xyt,openLocalDeform=stage)#因为这的stage为0，所以并没有真正使用软体形变
            o_rigid0, p_rigid0 = self.f_rigid_list[i](xyt,epochs0)#(xyt,step)
            o_rigid_all = o_rigid_all * o_rigid0[:, 0:1] # o_rigid_all = o_rigid_all*o_rigid0
            o_rigid_list.append(o_rigid0)
            h_local_list.append(p_rigid0["h_local"])
            h_global_list.append(p_rigid0["h_global"])
            h_global = p_rigid0["h_global"]
            loss_smooth = loss_smooth + p_rigid0["loss_smooth"]
            if self.use_UncertainLearning:
                mean_var.append([o_rigid0, p_rigid0["var"],"R"])
            if self.use_dynamicFeatureMask:
                l_m, l_t = self.f_rigid_list[i].getFeatureLen()
                k_m = l_m * self.f_rigid_list[i].kFeatureMask_motion()
                k_t = l_t * self.f_rigid_list[i].kFeatureMask_texture()
                loss_conciseR = loss_conciseR + (k_m**2) + (k_t**2)
                # torch.sigmoid(logit)
                loss_conciseR_full =loss_conciseR_full + l_m**2 + l_t**2
                printLog.append(["R:","m",k_m.item(),"/",l_m,";","t",k_t.item(),"/",l_t])# print("rigid*","k_m",k_m.item(),"/lm",l_m,";","k_t",k_t.item(),"/lt",l_t,";")
        if self.NUM_rigid>0: #将UV扩充为UVT，用于后面的软体运动叠加操作
            h_global = torch.cat([h_global, torch.zeros(h_global.shape[0], 1).cuda()], dim=1)

        # 2.软体
        o_soft_all = 1
        o_soft_list = []
        o_soft_mask_list = []
        loss_conciseS = torch.tensor(0.0)
        loss_conciseS_full = torch.tensor(0.0)
        for i in range(self.NUM_soft):
            o_soft0, p_soft0 = self.f_soft_list[i](
                xyt if (self.softHasSelfGlobal or self.motionSuperposition) else xyt+h_global, #xyt+h_global, #使用自己的运动还是刚体的运动
                step) #软体运动基于刚体运动
            o_soft0_gray = o_soft0[:, 0:1]
            if self.useSoftMask:#如果使用了软体遮挡
                o_soft_mask = self.f_soft_mask_list[i](xyt,epochs0)#(xyt, step)
                o_soft0_gray = o_soft0_gray * o_soft_mask + ( 1 - o_soft_mask ) # o_soft0 = o_soft0 * o_soft_mask + ( 1 - o_soft_mask )
                o_soft_mask_list.append( o_soft_mask )
            o_soft_all = o_soft_all * o_soft0_gray # o_soft_all = o_soft_all * o_soft0
            o_soft_list.append(o_soft0)
            if self.use_UncertainLearning:
                mean_var.append([o_soft0, p_soft0["var"],"S"])
            if self.use_dynamicFeatureMask: #用于复杂度的自适应调整
                l_m, l_t = self.f_soft_list[i].getFeatureLen()
                if self.f_soft_list[i].useGlobal==False and self.f_soft_list[i].useLocal==False:#如果没有整体运动也没有局部运动
                    l_m = 0 # 将运动神经网络视为不存在
                k_m = l_m * self.f_soft_list[i].kFeatureMask_motion()
                k_t = l_t * self.f_soft_list[i].kFeatureMask_texture()
                loss_conciseS = loss_conciseS + (k_m**2) + (k_t**2)
                loss_conciseS_full = loss_conciseS_full + l_m**2 + l_t**2 
                printLog.append(["S:","m",k_m.item(),"/",l_m,";","t",k_t.item(),"/",l_t])# # print("soft*","k_m",k_m.item(),"/lm",l_m,";","k_t",k_t.item(),"/lt",l_t,";")

        # 3.流体
        # o_fluid = 1 #
        o_fluid_all = 1
        o_fluid_list = []
        loss_conciseF = torch.tensor(0.0)
        loss_conciseF_full = torch.tensor(0.0)
        for i in range(self.NUM_fluid):
            o_fluid0,p_fluid0 = self.f_fluid_list[i](xyt,epochs0)#(xyt, step)
            o_fluid0_gray = o_fluid0[:, 0:1]
            # print("o_fluid0",o_fluid0.shape)
            # print("self.gradualImageLayers",self.gradualImageLayers)
            if self.gradualImageLayers:
                # alpha = self.get_mixing_alpha(i, step)
                # alpha = get_mixing_alpha_old(
                #     current_step=step, 
                #     warmup_steps=self.gradualImageLayers["warmup_steps"], 
                #     i=i, 
                #     total_layers=self.NUM_fluid)
                # o_fluid0 = alpha*o_fluid0+(1-alpha)*1
                alpha1,alpha2 = get_mixing_alpha(
                    current_step=step, 
                    warmup_steps=self.gradualImageLayers["warmup_steps"], 
                    i=i, 
                    total_layers=self.NUM_fluid)
                o_fluid0_gray = alpha1 * o_fluid0_gray + alpha2*o_fluid0_gray.detach().clone() +(1-alpha1-alpha2)*1
            o_fluid_all = o_fluid_all * o_fluid0_gray
            # if True:#使用流体层遮挡
            #     self.mask[start:end] + self.lossFunType["rv_eps"]
            o_fluid_list.append(o_fluid0)
            if self.use_UncertainLearning:
                mean_var.append([o_fluid0, p_fluid0["var"],"F"])
            if self.use_dynamicFeatureMask:
                _, l_t = self.f_fluid_list[i].getFeatureLen() #self.f_fluid_list
                k_t = l_t * self.f_fluid_list[i].kFeatureMask_texture()
                loss_conciseF = loss_conciseF + k_t**2
                loss_conciseF_full = loss_conciseF_full + l_t**2 
                printLog.append(["F:","t",k_t.item(),"/",l_t])# # print("fluid*","k_t",k_t.item(),"/lt",l_t,";")

        # if "vesselMaskInference" in self.configFluids and self.configFluids["vesselMaskInference"] and not vesselMask is None:
        if "vesselMaskInference" in self.configFluids and self.configFluids["vesselMaskInference"]:
            # if vesselMask is None:
            #     print("ERROR: vesselMask is None")
            if not(vesselMask is None):
                # vesselMask_clamp = torch.clamp(vesselMask,min=0.1,max=1)
                vesselMask_clamp = torch.clamp(vesselMask,min=self.lossFunType["vesselMask_eps"],max=1)
                # print("vesselMaskClamp",vesselMask_clamp.shape)
                # print("o_fluid_all", o_fluid_all.shape)
                # print("o_fluid_all",o_fluid_all)
                o_fluid_all = o_fluid_all*vesselMask_clamp + 1*(1-vesselMask_clamp)
                # print("o_fluid_all", o_fluid_all.shape)

        if self.NUM_fluid>0 and len(o_fluid_list)==1:
            o_fluid = o_fluid_list[0]#self.f2(xyt) 
            # print("o_fluid:",o_fluid)
            if torch.isnan(o_fluid.mean()):
                print("o_fluid is nan",o_fluid.mean())
                total_norm = torch.nn.utils.clip_grad_norm_(self.f2.parameters(), float('inf'))
                if torch.isnan(total_norm) or torch.isinf(total_norm) or total_norm > 1e4:
                    print('>>> 出现梯度爆炸！', total_norm)
                else:
                    print('>>> 没有梯度爆炸！', total_norm)

        o = o_rigid_all * o_soft_all * o_fluid_all
        if self.useDIP:
            o = (1-vesselMask) * o_rigid_all + vesselMask * o_fluid_all
        # print("o_rigid_all",o_rigid_all.shape)
        # print("o_soft_all", o_soft_all.shape)
        # print("o_fluid_all", o_fluid_all.shape)
        # print("o",o.shape)
        # o = o_rigid_all * o_soft_all # o = o_rigid_all * o_soft_all * (1.0 - o_fluid)
        # print("reconFlow:",self.v.reconFlow)
        # print("loss_conciseR , loss_conciseS , loss_conciseF:", loss_conciseR , loss_conciseS , loss_conciseF)
        # print("loss_conciseR_full , loss_conciseS_full , loss_conciseF_full:",loss_conciseR_full , loss_conciseS_full , loss_conciseF_full)
        if self.UncertainLearning["var=dif"]:
            # for mean, var, layerId in mean_var:
            for i in range(len(mean_var)):
                mean_var[i][1] = myVar
        return o , {
            "r": o_rigid_list,
            "s": o_soft_list,
            "f": o_fluid_list,
            # "f_old": o_fluid,
            "o_soft_mask_list":o_soft_mask_list, #为了省事，这个对象在第二参数和第三参数里面都有输出
        } ,{
            "h_local_list":h_local_list,#这里的原始版本是"h_local_list":h_local_list,现在修改后要注意兼容性问题
            "h_global_list":h_global_list,
            "o_rigid_all":o_rigid_all,
            "o_soft_all":o_soft_all,
            "o_fluid_all":o_fluid_all,
            "loss_smooth":loss_smooth,
            "loss_concise" :(loss_conciseR + loss_conciseS + loss_conciseF)/(loss_conciseR_full + loss_conciseS_full + loss_conciseF_full + 10**-5),
            "loss_conciseR":loss_conciseR/(loss_conciseR_full + 10**-5),
            "loss_conciseS":loss_conciseS/(loss_conciseS_full + 10**-5),
            "loss_conciseF":loss_conciseF/(loss_conciseF_full + 10**-5),
            "printLog":printLog,
            # "var":self.product_variance(mean_var,None),
            "mean_var":mean_var,
            # "o_soft_mask_list":o_soft_mask_list, #在第二参数中用于训练的loss2, 在第三参数中用于推理的getVideo
        }#输出三样东西：重构结果、分层结果、相关参数
    
    def _product_variance_add(self, mean_var, s0):#用于不确定学习
        if not self.use_UncertainLearning:
            return None
        sum0 = 0
        for mean, var, layerId in mean_var:
            if s0 is None or len(s0.split(layerId)):
                sum0 += var.to(dtype=torch.float64)
        return sum0 
    
    def _product_variance_mul_err(self, mean_var, s0):#用于不确定学习
        """
            计算相互独立随机变量乘积的方差。
            参数:mean_std: iterable of [mean_tensor, var_tensor]
            返回:var_product: 乘积变量的方差 (torch.Tensor, 标量)
        """
        if not self.use_UncertainLearning:
            return None
        prod_mean_sq_plus_var = 1# torch.tensor(1.0, dtype=torch.float64)  # 累乘 (μ^2+σ^2)
        prod_mean = 1# torch.tensor(1.0, dtype=torch.float64)              # 累乘 μ
        for mean, var, layerId in mean_var:
            if s0 is None or len(s0.split(layerId)):
                mean = mean.to(dtype=torch.float64)
                var = var.to(dtype=torch.float64)
                prod_mean_sq_plus_var *= (mean ** 2 + var)
                prod_mean *= mean
        var_product = prod_mean_sq_plus_var - prod_mean ** 2 # σ^2 = ∏(μ_i^2 + σ_i^2) - ∏(μ_i^2)
        return var_product
    
    def _product_variance_mul(self, mean_var, s0):#用于不确定学习
        """
            计算相互独立随机变量乘积的方差。
            参数:mean_std: iterable of [mean_tensor, var_tensor]
            返回:var_product: 乘积变量的方差 (torch.Tensor, 标量)
            X=R*S*F = w * A * B
            D(X) = w^2 * [E(AB)^2 -E(A)^2*E(B)^2]
        """
        if not self.use_UncertainLearning:
            return None
        prod_mean_sq_plus_var = 1 # torch.tensor(1.0, dtype=torch.float64)  # 累乘 (μ^2+σ^2)
        prod_mean = 1 # torch.tensor(1.0, dtype=torch.float64)              # 累乘 μ
        k = 1
        for mean, var, layerId in mean_var:
            if s0 is None or len(s0.split(layerId)): #该层作为随机变量
                mean = mean.to(dtype=torch.float64)
                var = var.to(dtype=torch.float64)
                prod_mean_sq_plus_var *= (mean ** 2 + var)
                prod_mean *= mean
            else: #该层作为常数项
                k *= mean
        var_product = prod_mean_sq_plus_var - prod_mean ** 2 # σ^2 = ∏(μ_i^2 + σ_i^2) - ∏(μ_i^2)
        var_product *= ( k**2 )
        return var_product
    
    def _product_variance_mul(self, mean_var, s0):#用于不确定学习
        if not self.use_UncertainLearning:
            return None
        prod_mean_sq_plus_var = 1 # torch.tensor(1.0, dtype=torch.float64)  # 累乘 (μ^2+σ^2)
        prod_mean = 1 # torch.tensor(1.0, dtype=torch.float64)              # 累乘 μ
        k = 1
        for mean, var, layerId in mean_var:
            if s0 is None or len(s0.split(layerId)): #该层作为随机变量
                mean = mean.to(dtype=torch.float64)
                var = var.to(dtype=torch.float64)
                prod_mean_sq_plus_var *= (mean ** 2 + var)
                prod_mean *= mean
            else: #该层作为常数项
                k *= mean
        var_product = prod_mean_sq_plus_var - prod_mean ** 2 # σ^2 = ∏(μ_i^2 + σ_i^2) - ∏(μ_i^2)
        var_product *= ( k**2 )
        return var_product

    def _product_variance(self, mean_var, s0):#用于不确定学习
        type0 = self.UncertainLearning["product_variance_type"]#{"mul_err":最开始错误的版本，"mul","add"}
        if type0 =="mul":
            return self._product_variance_mul(mean_var, s0)
        elif type0 =="add":
            return self._product_variance_add(mean_var, s0)
        elif type0=="mul_err":
            return self._product_variance_mul_err(mean_var, s0)
        else:
            print("myERR: Decouple_rigid.py: self.UncertainLearning[product_variance_type]")
            exit(0)


    def loss(self, xyt, step,epochs0, start, end,openLocalDeform,
             lossParam=None,
             lossParam_vessel=None,
             xyt_vessel=None,start_vessel=None,end_vessel=None):
        if self.lossType==1:#废弃代码
            return self.loss1(xyt, step,epochs0, start, end,openLocalDeform,xyt_vessel)
        elif self.lossType==2:
            vesselMask = self.mask[start:end]
            l = self.loss2(
                        xyt,  
                        step,
                        epochs0, 
                        start, end,
                        openLocalDeform,
                        lossParam,
                        vesselMask,
                        self.ground_truth #不只是血管
                    ) 
            if not(xyt_vessel is None):
                if not((lossParam_vessel["ra"] is None) and (lossParam_vessel["rm"] is None) and (lossParam_vessel["rv"] is None)):
                    l = l + self.loss2(
                        xyt_vessel, step,epochs0, start_vessel, end_vessel, openLocalDeform,
                        lossParam_vessel,
                        torch.ones_like(xyt_vessel),
                        self.ground_truth_vessel) #只包含血管
            return l

    def loss1(self, xyt, step,epochs0, start, end,openLocalDeform):
        o, layers, p = self.forward(xyt,openLocalDeform)#纹理学习
        #局部

        # 一、整体重构损失 loss=M*(S*R-O)
        eps=10**-10
        loss_recon = torch.log(
            (self.ground_truth[start:end].abs()+eps)/(o.abs()+eps)
        ).abs()
        # print("useMask",self.v.useMask)
        if self.v.useMask:#if False: #self.v.useMask:
            loss_recon = loss_recon*self.mask[start:end]
            loss_recon = loss_recon.sum()/(self.mask[start:end].sum()+1e-8)
        else:
            loss_recon = loss_recon.mean()
        
        # 二、刚体重构损失 loss=(R-O)
        loss_recon_rigid=0
        if self.openReconLoss_rigid:
            loss_recon_rigid = torch.log(
                (self.ground_truth[start:end].abs()+eps)/(p["o_rigid_all"].abs()+eps)
            ).abs()
            loss_recon_rigid = loss_recon_rigid.mean()
        # loss_recon = ((o - ground_truth[start:end]) ** 2).mean() * (10**5)
        if False:# 不对血管区域进行重建监督
            loss_recon = (((1.0-o_fluid)*(o - ground_truth[start:end])) ** 2).mean()*10.
        # if False:
        #     loss_recon = ((self.log(o) - ground_truth[start:end]) ** 2).mean() * 10.
        # 一、刚体
        loss_rigid = 0 #刚体的局部位移尽量小
        if False:
            for i in range(self.NUM_rigid):
                loss_rigid = loss_rigid + p["h_local_list"][i].abs().mean()  # 刚体的局部位移尽量少
            loss_rigid = loss_rigid + (p["o_rigid_all"]-0).abs().mean()#刚体层级尽量暗一些
        loss_rigid = 0 
        # 二、软体
        loss_soft = 0 # (1. - p["o_soft_all"]).abs().mean() * weight_init[1] #(0.1) # 软体的暗度
        # 三、流体 # 减少流体的信息量
        loss_fluid = 0 # fluidInf(o_fluid.abs()) * weight_init[2] #1 # 减少流体的信息量

        
        loss_smooth=0 # 刚体整体运动的平滑损失
        if self.useSmooth:
            # for i in range(self.NUM_rigid):
            #     h = p["h_global_list"][i]#全局位移(包括旋转、放缩)参数
            #     t = xyt[:, [-1]]#全局位移只受到时间的影响
            #     loss_smooth = loss_smooth+jacobian(h, t).abs().mean()#全局位移的变化尽量平缓
            #     #离谱，离了大谱，代码说这里的h和t没有构建任何计算图依赖关系
            loss_smooth = p["loss_smooth"] # 权重为 1



        loss = loss_recon + loss_recon_rigid + loss_soft + loss_fluid + loss_rigid + loss_smooth*self.weight_smooth

        self.layers = layers
        # if not loss_smooth==0:#不对劲，很不对劲，这里的平滑损失貌似一直为0 #如果梯度一直为0，说明刚体没有没有任何运动
        #     print(step,"Step [%04d]: loss=%0.8f, recon=%0.8f, loss_rigid=%0.4f, loss_smooth=%0.4f" % (
        #             step, loss, loss_recon, loss_rigid, loss_smooth))
        #     print("loss_smooth此时不为0") #平滑损失 #速度为0
        if not step % 10: # :100:#500:#200:
            # print("Step [%04d]: loss=%0.8f, recon=%0.8f, loss_soft=%0.8f, loss_fluid=%0.8f, loss_rigid=%0.4f" % (
            #     step, loss, loss_recon, loss_soft , loss_fluid , loss_rigid))
            if self.useSmooth:
                print("Step [%04d]: loss=%0.8f, recon=%0.8f, recon2=%0.8f, loss_rigid=%0.4f, loss_smooth=%0.4f" % (
                    step, loss, loss_recon, loss_recon_rigid, loss_rigid, loss_smooth))
            else:
                print("Step [%04d]: loss=%0.8f, recon=%0.8f, recon2=%0.8f, loss_rigid=%0.4f" % (
                    step, loss, loss_recon, loss_recon_rigid, loss_rigid))
            # print("i_r0:", i_r0.item(),"; i_s0:", i_s0.item(),"; i_f0:", i_f0.item(),"\ntemp",
            #       [temp[0].item(),temp[1].item(),temp[2].item()])
            # print("i_r",i_r.item(), "\twr", wr.item()) # i_f为0
            # print("i_s",i_s.item(), "\tws", ws.item())
            # print("i_f",i_f.item(), "\twf", wf.item()) #wr、ws为无穷大
            # print(self.log(torch.tensor([0.0])))
        return loss

    def loss2_old(self, xyt, step,epochs0, start, end,openLocalDeform):
        o, layers, p = self.forward(xyt,openLocalDeform)#纹理学习
        #局部

        eps=10**-10
        R=p["o_rigid_all"]
        S=p["o_soft_all"]
        R_clone = R.detach().clone() # 避免梯度回传
        S_clone = S.detach().clone()
        # 一、软体有遮挡重构损失 loss=M*(S*R-O)
        loss_recon_soft = torch.log(
            (self.ground_truth[start:end].abs()+eps)/((S*R_clone).abs()+eps)
        ).abs()
        loss_recon_soft = loss_recon_soft*self.mask[start:end]
        loss_recon_soft = loss_recon_soft.sum()/(self.mask[start:end].sum()+1e-8)

        
        # 二、刚体无遮挡重构损失 loss=(R-O)
        loss_recon_rigid = torch.log(
                (self.ground_truth[start:end].abs()+eps)/((S_clone*R).abs()+eps)
            ).abs()
        loss_recon_rigid = loss_recon_rigid.mean()
        
        # 三、平滑损失
        loss_smooth=0 # 刚体整体运动的平滑损失
        if self.useSmooth:
            loss_smooth = p["loss_smooth"] # 权重为 1

        loss = loss_recon_soft + loss_recon_rigid + loss_smooth*self.weight_smooth

        self.layers = layers
        if not step % 100:
            if self.useSmooth:
                print("Step [%04d]: loss=%0.8f, recon_soft=%0.8f, recon_rigid=%0.8f, loss_smooth=%0.4f" % (
                    step, loss, loss_recon_soft, loss_recon_rigid, loss_smooth))
            else:
                print("Step [%04d]: loss=%0.8f, recon_soft=%0.8f, recon_rigid=%0.8f" % (
                    step, loss, loss_recon_soft, loss_recon_rigid))

        return loss

    def loss2(self, xyt, step,epochs0, start, end,openLocalDeform,lossParam,vesselMask,ground_truth):
        if self.UncertainLearning["var=dif"]:
            if self.UncertainLearning["var=dif(norm)"]:
                myVar = (self.pixels_dif[start:end] - self.pixels_dif.mean())/self.pixels_dif.std() + 1
            else:
                myVar = self.pixels_dif[start:end] - self.pixels_dif.mean() + 1
            myVar[myVar<(10**-9)]=10**-9 #避免为负数
            # # myVar = self.pixels_dif[start:end] - self.pixels_dif.mean() + 1
            # myVar = self.pixels_dif
            # print("self.pixels_dif",self.pixels_dif.mean())
            # print("self.pixels",self.pixels.mean())
            # print("1/self.pixels",(1/(self.pixels+10**-9)).mean())
            # print("1/self.pixels ** 2",((1/(self.pixels+10**-9))**2).mean())
            # print("myVar0",myVar.min(),myVar.mean(),myVar.max())
            # myVar = self.pixels_dif - self.pixels_dif.mean() + 1
            # print("myVar1",myVar.min(),myVar.mean(),myVar.max())
            # myVar = (self.pixels_dif - self.pixels_dif.mean())*2 + 1
            # # print("myVar2",myVar.min(),myVar.mean(),myVar.max())
            # # print("std",self.pixels_dif.std(),1/self.pixels_dif.std())
            # myVar = (self.pixels_dif - self.pixels_dif.mean())/self.pixels_dif.std() + 1
            # myVar[myVar<(10**-9)]=10**-9
            # print("myVar3",myVar.min(),myVar.mean(),myVar.max())
            # # # w=0.5
            # # # myVar = w*myVar+(1-w)*1
            # # print("myVar3",myVar.min(),myVar.mean(),myVar.max())
            # # print("self.pixels_dif.mean()",self.pixels_dif.shape, "mean:", self.pixels_dif.mean(),"max:",self.pixels_dif.max(),"min:",self.pixels_dif.min())
            # # print("self.pixels",self.pixels.shape,self.pixels.max(),self.pixels.min())
            # exit(0)
        else : 
            myVar = None
        o, layers, p = self.forward(xyt,openLocalDeform, step ,epochs0,vesselMask = vesselMask, myVar=myVar)#纹理学习

        eps=10**-10
        R=p["o_rigid_all"]
        S=p["o_soft_all"]
        F=p["o_fluid_all"]#layers["f"]
        R_clone = R.detach().clone() if self.NUM_rigid>0 else 1
        S_clone = S.detach().clone() if self.NUM_soft>0 else 1
        F_clone = F.detach().clone() if self.NUM_fluid>0 else 1

        # 零、辅助数据重构损失
        loss_recon_flow = torch.tensor(0.0) #让每一层都接近目标数据？
        if False:#self.v.reconFlow:
            layers_list=[]
            for l in layers["r"]:
                layers_list.append(l[:, 1:])
            for l in layers["s"]:
                layers_list.append(l[:, 1:])
            for l in layers["f"]:
                layers_list.append(l[:, 1:]) # torch.Size([131072, 3])
            for l in layers_list:
                loss_recon_flow = loss_recon_flow + (( self.pixels[start:end, 1:] - l ) ** 2).mean()
            loss_recon_flow = 0*loss_recon_flow / len(layers_list)
        
        def getData_old(s0): #优化选项后面细化为: 整体运动、局部运动、纹理
            if s0=="S,R" or s0=="R,S":  return R*S  #刚体软件都优化
            elif s0=="S":  return R_clone*S #只优化软体层
            elif s0=="R":  return R*S_clone #只优化刚体层
            # elif s0=="SC*RC":  return S_clone*R_clone
            else: print("Decouple_rigid中loss函数参数错误")
        def getData(s0): #优化选项后面细化为: 整体运动、局部运动、纹理
            R2=R if len(s0.split("R")) else R_clone
            S2=S if len(s0.split("S")) else S_clone
            F2=F if len(s0.split("F")) else F_clone
            if self.useDIP and len(s0.split("R")) and len(s0.split("S")):
                MERGE = (1-vesselMask) * R2 + vesselMask * F2
            else:
                MERGE = R2*S2*F2
            return MERGE, self._product_variance(p['mean_var'],s0)
        # def getLossMSE(pred_mean, pred_var=None, tag=None):
        #     y = ground_truth[start:end]
        #     l0 = (y - pred_mean)**2
        #     if self.use_UncertainLearning and (not pred_var is None):
        #         pred_var += self.UncertainLearning["var_dias"]
        #         w_reg = self.UncertainLearning["weight_regular"][tag]
        #         l0 = l0 / (pred_var * 2) +  w_reg * torch.log(pred_var) / 2
        #         l0 *= self.UncertainLearning["weitht_all"]
        #     return l0
        def getMyLoss(baseType0, pred_mean, pred_var=None, tag=None):
            y = ground_truth[start:end]
            baseType = baseType0.split("_")[0] # "MSE_UL" => "MSE"
            if baseType=="MSE":
                l0 = (y - pred_mean)**2
            elif baseType=="myLog":#else:#"myLog"
                l0=torch.log(
                    (y.abs()+eps)/((pred_mean).abs()+eps)
                ).abs()
            elif baseType=="myLogSquare":#会让损失函数的数值变大
                y_ = torch.log(y.abs()+eps)
                pred_mean_ = torch.log(pred_mean.abs()+eps)
                l0=(y_ - pred_mean_)**2
            else:
                print("myErr: Decouple_rigid.py . def getMyLoss . baseType=",baseType)
                exit(0)
            if len(baseType0.split("_"))>1:
                tagUL = baseType0.split("_")[1]
                if tagUL=="noUL": pred_var=None
            else:#如果没有标注是否使用不确定学习(为了兼容旧版参数列表)
                if baseType=="myLog": pred_var=None # myLog默认不使用不确定学习
            if self.use_UncertainLearning and (not pred_var is None):
                pred_var += self.UncertainLearning["var_dias"]
                w_reg = self.UncertainLearning["weight_regular"][tag]
                l0 = l0 / (pred_var * 2) +  w_reg * torch.log(pred_var) / 2
                l0 *= self.UncertainLearning["weitht_all"]
            return l0

            
        # 一、有遮挡重构损失 loss=M*(S*R-O)
        # 1.1 背景重构损失
        loss_recon_mask = torch.tensor(0.0) #背景重构损失
        if not lossParam["rm"] is None:
            rm_in, rm_in_var=getData(lossParam["rm"])
            loss_recon_mask = getMyLoss(self.lossFunType["rm"], rm_in, rm_in_var,"rm")
            m0 = 1-vesselMask#self.mask[start:end]
            if "rmBinarization" in self.lossFunType and self.lossFunType["rmBinarization"]:
                m0= m0.clone()
                m0[m0<1]=0
            loss_recon_mask = (loss_recon_mask*m0).sum()/(m0.sum()+1e-8)
        # 1.2 前景重构损失
        loss_recon_vessel = torch.tensor(0.0) #血管重构损失
        if not lossParam["rv"] is None:
            rv_in, rv_in_var=getData(lossParam["rv"])
            loss_recon_vessel = getMyLoss(self.lossFunType["rv"],rv_in, rv_in_var,"rv")
            m0 = torch.clamp(vesselMask, min=self.lossFunType["rv_eps"]) # m0 = vesselMask + self.lossFunType["rv_eps"]
            loss_recon_vessel = (loss_recon_vessel*m0).sum()/(m0.sum()+1e-8)
        
        # 二、无遮挡重构损失 loss=(R-O)
        loss_recon_all = torch.tensor(0.0) # 整体重构损失
        if not lossParam["ra"] is None:
            ra_in, ra_in_var=getData(lossParam["ra"])
            loss_recon_all_type = self.lossFunType["ra"]#self.loss_recon_all_type
            if torch.isnan(ra_in.mean()):
                print("ra_in is nan.",ra_in.mean()) #ra_in is None. tensor(nan, device='cuda:0', grad_fn=<MeanBackward0>)
                exit(0)
            if loss_recon_all_type=="atten_d":#类似最大值的思想
                temperature = 0.1**2 #1.0 # 温度参数调节注意力集中程度
                # temperature越小，越关注最大误差（类似max）
                # temperature越大，越接近平均（类似mean）
                errors = ( ground_truth[start:end] - ra_in )**2
                attention_weights = torch.softmax(errors.clone().detach()/ temperature, dim=0) 
                loss_recon_all = (attention_weights * errors).sum()
            elif loss_recon_all_type=="atten":#类似最大值的思想(估计会不稳定)
                temperature = 1.0
                # 温度参数调节注意力集中程度
                # temperature越小，越关注最大误差（类似max）
                # temperature越大，越接近平均（类似mean）
                errors = ( ground_truth[start:end] - ra_in )**2
                attention_weights = torch.softmax(errors/ temperature, dim=0) # 使用softmax让大误差获得更多关注
                loss_recon_all = (attention_weights * errors).sum()
            else:
                loss_recon_all = getMyLoss(loss_recon_all_type,ra_in, ra_in_var,"ra")#getLossMSE(ra_in, ra_in_var,"ra")
                loss_recon_all = loss_recon_all.mean()
        
        # 三、平滑损失
        loss_smooth=torch.tensor(0.0) # 刚体整体运动的平滑损失
        if self.useSmooth:
            loss_smooth = p["loss_smooth"] # 权重为 1

        loss_concise=torch.tensor(0.0)
        if self.use_dynamicFeatureMask:
            loss_concise = p["loss_concise"]

        # # 四、非空白损失 #blank
        # loss_blank = torch.tensor(0.0)
        # if "blank" in lossParam:
        #     if lossParam["blank"]=="F":
        #         (1-F).abs()

        # 四、分量小于总量 Any component is less than the total
        loss_component = torch.tensor(0.0) # 分量约束 #应该比重构损失要小、为啥更大？
        if self.weight_component>0:
            raw = ground_truth[start:end]
            loss_component = (torch.clamp(raw-R,min=0)**2 + 
                              torch.clamp(raw-S,min=0)**2 + 
                              torch.clamp(raw-F,min=0)**2)/3 #让分量变亮一些
            loss_component = loss_component.mean()

        # 五、MASK二值化损失
        loss_binaryMask_all = torch.tensor(0.0)
        for masklayer in layers["o_soft_mask_list"]:
            loss_binaryMask_all = loss_binaryMask_all + ( (masklayer-0.5)**2 ).mean()
        if len( layers["o_soft_mask_list"] ) > 0 :
            loss_binaryMask_all = loss_binaryMask_all / len( layers["o_soft_mask_list"] )
        if loss_binaryMask_all>0:
            loss_binaryMask_all = 1/loss_binaryMask_all

        # 六、软体褪色损失
        loss_softFade = torch.tensor(0.0)
        if self.weight_softFade>0:
            loss_softFade = S.mean()-S.min() #最小值与平均值 #必须是金字塔结构
            if loss_softFade<0:loss_softFade=loss_softFade*0
            loss_softFade = loss_softFade**5



        loss = (loss_recon_mask + loss_recon_all + loss_recon_vessel + 
                loss_smooth * self.weight_smooth + 
                loss_concise * self.weight_concise + 
                loss_component * self.weight_component + 
                loss_softFade * self.weight_softFade +
                loss_binaryMask_all + 
                loss_recon_flow)



        self.layers = layers
        if self.saveLog:
            # soft0  = self.f_soft_list[0]
            # fluid0 = self.f_fluid_list[0]
            # rigid0 = self.f_rigid_list[0]
            lossSave=[
                epochs0,
                loss_recon_all.item(),
                loss_recon_mask.item(),
                loss_recon_vessel.item(),
                loss_concise.item(),
                loss_component.item(),
                # rigid0.kFeatureMask_motion.get(), # k_rigid_motion
                # rigid0.kFeatureMask_texture.get(),# k_rigid_texture
                # soft0.kFeatureMask_motion.get(), # k_soft_motion
                # soft0.kFeatureMask_texture.get(),# k_soft_texture
                # fluid0.kFeatureMask_texture.get(),# k_fluid_texture
            ]
            if self.use_dynamicFeatureMask:
                for i in range(self.NUM_rigid):
                    lossSave.append(
                        self.f_rigid_list[i].kFeatureMask_motion.get()
                    )
                    lossSave.append(
                        self.f_rigid_list[i].kFeatureMask_texture.get()
                    )
                for i in range(self.NUM_soft):
                    lossSave.append(
                        self.f_soft_list[i].kFeatureMask_motion.get()
                    )
                    lossSave.append(
                        self.f_soft_list[i].kFeatureMask_texture.get()
                    )
                for i in range(self.NUM_fluid):
                    lossSave.append(
                        self.f_fluid_list[i].kFeatureMask_texture.get()
                    )
            write_csv(self.csv_loss_path, lossSave)
        if (step % 100 == 0):# or (step ==1999) :
            # print("loss_concise",loss_concise)
            # if self.NUM_fluid>0:
            #     total_norm = torch.nn.utils.clip_grad_norm_(self.f2.parameters(), float('inf'))# 计算全局梯度范数（不裁剪）
            #     eps = 1e-7          # 比默认的 1e-8 稍宽松，也可设 1e-6/1e-5
            #     if torch.isnan(total_norm) or torch.isinf(total_norm):
            #         print('>>> 梯度爆炸(NaN/Inf)!', total_norm)
            #     elif total_norm < eps:
            #         print('>>> 梯度消失！', total_norm)
            #     else:
            #         print('>>> 梯度正常！', total_norm)
            if self.useSmooth:
                print("Step [%04d]: loss=%0.8f, recon_mask=%0.8f, recon_all=%0.8f, loss_smooth=%0.4f" % (
                    step, loss, loss_recon_mask, loss_recon_all, loss_smooth * self.weight_smooth))
            else: # 不用平滑损失
                # if self.loss_recon_all_type=="MSE": #整体重构损失
                    # print("Step [%04d]: loss=%0.8f, recon_mask=%0.8f, recon_all=%0.8f" % (
                    #     step, loss, loss_recon_mask, loss_recon_all))
                    # print("Step [%04d]: loss=%0.8f, recon_mask=%0.8f, recon_vess=%0.8f, recon_al=%0.8f, bMaskA=%0.8f, conciseR=%0.8f, conciseS=%0.8f" % (
                    #                     step, loss, loss_recon_mask, loss_recon_vessel, loss_recon_all, loss_binaryMask_all, p["loss_conciseR"], p["loss_conciseS"]))
                    # print("Step [%04d]: loss=%0.8f, recon_b=%0.8f, recon_vess=%0.8f, recon_all=%0.8f, componet=%0.8f, conciseR=%0.8f, conciseS=%0.8f, loss_conciseF=%0.8f loss_recon_flow=%0.8f" % (
                    #        step, loss, loss_recon_mask, loss_recon_vessel, loss_recon_all, loss_component, p["loss_conciseR"], p["loss_conciseS"], p["loss_conciseF"], loss_recon_flow))
                    print("Step[%04d]: l=%0.6f, recon_b=%0.6f, recon_vess=%0.6f, recon_all=%0.6f, comp=%0.6f, c=%0.6f, sF=%0.6f, cR=%0.6f, cS=%0.6f, cF=%0.6f rflow=%0.6f" % (
                           step, loss, loss_recon_mask, loss_recon_vessel, loss_recon_all, loss_component, 
                           loss_concise * self.weight_concise, 
                           loss_softFade * self.weight_softFade,
                           p["loss_conciseR"], p["loss_conciseS"], p["loss_conciseF"], 
                           loss_recon_flow))
                    # print("printLog:\n",p["printLog"])
                    if self.use_UncertainLearning:
                        for mean0000, var0, layerId in p['mean_var']:
                            print(layerId,":", var0.mean().item(),";",end="")
                        print()
                    if False:
                        print('\n'.join(' '.join(map(str, row)) for row in p["printLog"]))
                # else:
                #     print("Step [%04d]: loss=%0.8f, recon_mask=%0.8f, recon_all=%0.8f, recon_all0=%0.8f" % (
                #         step, loss, loss_recon_mask, loss_recon_all,loss_recon_all0))

        return loss

    def getNetAll(self): #获取所有子图层对应的神经网络
        netAll = []
        for i in range(self.NUM_rigid):
            netAll.append(self.f_rigid_list[i])
        for i in range(self.NUM_soft):
            netAll.append(self.f_soft_list[i])
        for i in range(self.NUM_fluid):
            netAll.append(self.f_fluid_list[i])
        return netAll
    
    def setLevel(self, level):
        for net0 in self.getNetAll():
            net0.kFeatureMask_motion.set(level)
            net0.kFeatureMask_texture.set(level)

    def train(self,
              epochs,total_steps,
              lossParam=None, 
              lossParam_vessel=None,
              batch_size_scale = 1.0,
              singleTrainVessel = False ):
        if self.NUM_fluid==1:
            gradientMonitor = GradientMonitor(self.f2)
        model_input = self.model_input
        model_input_vessel = self.model_input_vessel

        # print("1;self.parameters",self.parameters)
        optim = torch.optim.Adam(lr=1e-4, params = itertools.chain.from_iterable(self.parameters))
        # print("2;self.parameters",self.parameters)
        # optim = torch.optim.Adam(lr=1e-4, params=chain(self.parameters))

        # batch_size =  (self.v.H * self.v.W) // 8  # 32768 #每张图片分为8个batch
        '''
            之前帧数更小为啥最后的拟合效果更好: 之前batch大小固定、帧数小的话训练训练次数更多
        '''
        # batch大小与帧数无关
        # batch_size = (self.v.H * self.v.W) // 8
        batch_size = int( batch_size_scale * self.v.H * self.v.W) 
        print("batch_size_scale:",batch_size_scale,"\tbatch_size:",batch_size)
        # batch大小与帧数有关
        # batch_size = ( self.v.H * self.v.W * self.v.num_frames) // (8*200)
        # batch_size = int( batch_size_scale * self.v.H * self.v.W ) // (8*200) #batch变小了，并且帧约小的视频训练的越少
        if not (epochs is None):    
            total_steps = int((epochs * len(model_input)) / batch_size)
        print("训练一遍所有数据需要的次数:", len(model_input) // batch_size)
        print("总共训练了多少遍数据:", total_steps*batch_size / len(model_input) )
        for step in range(total_steps): #生成纹理、整体运动
            start = (step * batch_size) % len(model_input) # len(model_input) 是像素点的总数
            end = min(start + batch_size, len(model_input))
            xyt = model_input[start:end].requires_grad_()

            # singleTrainVessel = True#是否单独学习血管区域
            if singleTrainVessel: #与背景区域使用相同大小的batch块
                start_vessel = (step * batch_size) % len(model_input_vessel) 
                end_vessel = (start_vessel + batch_size)% len(model_input_vessel)
                if end_vessel<=start_vessel:
                    end_vessel = len(model_input_vessel)
                xyt_vessel = model_input_vessel[start_vessel:end_vessel].requires_grad_()
            else:
                xyt_vessel = None
                start_vessel=None
                end_vessel=None
            
            if not self.SN_J: #如果不使用多level联合训练
                loss = self.loss(xyt, 
                                step,step*batch_size/len(model_input),
                                start,end,self.openLocalDeform,
                                lossParam=lossParam,
                                lossParam_vessel=lossParam_vessel,
                                xyt_vessel=xyt_vessel,
                                start_vessel=start_vessel,
                                end_vessel=end_vessel
                                )
            else: #如果使用多level联合训练
                loss = 0
                for level in self.SN_J:
                    self.setLevel(level)
                    loss = loss + self.loss(xyt, 
                                step,step*batch_size/len(model_input),
                                start,end,self.openLocalDeform,
                                lossParam=lossParam,
                                lossParam_vessel=lossParam_vessel,
                                xyt_vessel=xyt_vessel,
                                start_vessel=start_vessel,
                                end_vessel=end_vessel
                                )
                self.setLevel(self.SN_J[0])
            optim.zero_grad()
            loss.backward()
            optim.step()
            if self.quickUpdate_dynamicFeatureMask["use"] and step<self.quickUpdate_dynamicFeatureMask["ending"] and step>self.quickUpdate_dynamicFeatureMask["starting"] and not step % self.quickUpdate_dynamicFeatureMask["interval"]:
                for net in self.getNetAll():
                    net.kFeatureMaskUpdate(self.quickUpdate_dynamicFeatureMask["type"])
            if self.SN_D:
                if step<self.SN_D_config["ending"] and step>self.SN_D_config["starting"] and not step % self.SN_D_config["interval"]:
                    for net in self.getNetAll():
                        net.kFeatureMaskUpdate2Level(self.SN_D)
                elif step>=self.SN_D_config["ending"]:
                    self.weight_concise = 0
                


            if not step % 100 and step>0 and self.NUM_fluid==1:
                gradientMonitor.analyze(step)

            if False:
                if loss<0.1**5: #重构损失足够小的时候退出,达到这个标注后仍然有问题
                    print("step",step,";loss",loss)
                    break
            if True:
                if not step==total_steps-1: #最后一次迭代就不用更新MASK了，训练都要结束了、更新也用不上了
                    self._updateMask(step*batch_size/len(model_input))
            else: # 旧版
                if not step==total_steps-1: #最后一次迭代就不用更新MASK了，训练都要结束了、更新也用不上了
                    self._updateMask(step) #在训练过程中更新MASK

        if self.NUM_fluid==1:
            gradientMonitor.close()

        # for i in range(self.NUM_rigid): # 遍历全部的刚体层
        #     f_2D = self.f_rigid_list[i].f_2D # 一个刚体层的纹理
        #     for param in f_2D.parameters():
        #         param.requires_grad = False  # 关闭梯度计算
        #     g_global = self.f_rigid_list[i].g_global
        #     for param in g_global.parameters():
        #         param.requires_grad = False  # 关闭梯度计算
        # for step in range(total_steps): #生成局部运动
        #     start = (step * batch_size) % len(model_input)
        #     end = min(start + batch_size, len(model_input))
        #     xyt = model_input[start:end].requires_grad_()
        #     loss = self.loss(xyt, step,start,end,stage=1)
        #     optim.zero_grad()
        #     loss.backward()
        #     optim.step()

    def getVideo(self, stage):
        import time
        start = time.time()
        print("开始逐帧推理")
        ####################################开始使用MASK####################################
        def get_video_tensor(path):
            """
            从指定路径加载视频帧，转换为张量
            Args:
                path: 视频帧图片所在的文件夹路径
            Returns:
                video_tensor: 形状为 (N, C, H, W) 的张量
            """
            # 获取文件夹中的所有图片文件
            frames = sorted([f for f in os.listdir(path) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))])
            
            if not frames:
                raise ValueError(f"No image files found in directory: {path}")
            
            video = []
            
            # 如果没有设置transform，使用默认的ToTensor
            transform = self.transform if hasattr(self, 'transform') else ToTensor()
            
            for frame_name in frames:
                img_path = os.path.join(path, frame_name)
                img = Image.open(img_path).convert('L')  # 转换为灰度图，如果已经是灰度图则保持
                img = transform(img)
                
                # 确保张量有正确的通道数
                if img.dim() == 2:  # 如果只有高度和宽度，添加通道维度
                    img = img.unsqueeze(0)  # 变为 (1, H, W)
                
                video.append(img)
            
            # 将所有帧堆叠成一个张量
            return torch.stack(video, 0)
        if "vesselMaskInference" in self.configFluids and self.configFluids["vesselMaskInference"]:
            mask_video = get_video_tensor(self.maskPath)
            mask_video = mask_video.cuda()  # 移到GPU上
        else:
            mask_video=None
        ####################################完成使用MASK####################################
        memoryOpt() # 1.32GB , 1.44GB
        if True:#with torch.inference_mode(): #使用 PyTorch 1.9+ 更快的 inference_mode #1.31=>1.33
        # torch.inference_mode应该与torch.no_grad是等效的，但是inference_mode在windows环境下容易报错
            N, C, H, W = self.v.video.size()  # 帧数、通道数、高度、宽度
            # 创建空列表存储每帧预测结果
            pred_frames = []
            layers_frames = {
                # "r": [],
                # "s": [],
                # "f": []
            }
            p_frames = {
                # "o_rigid_all": [],
                # "o_soft_all": []
            }
            if self.NUM_fluid>0:
                layers_frames["f"]=[]
                p_frames["o_fluid_all"]=[]
            if self.NUM_rigid>0:
                layers_frames["r"]=[]
                p_frames["o_rigid_all"]=[]
            if self.NUM_soft>0:
                layers_frames["s"]=[]
                p_frames["o_soft_all"]=[]
                if self.useSoftMask:
                    layers_frames["o_soft_mask_list"]=[]
            # 生成时间轴的归一化值（-1到1）
            t_vals = torch.linspace(-1, 1, steps=N).cuda() if N > 1 else torch.zeros(1).cuda()

            # 逐帧推理
            with torch.no_grad():
                for i in range(N):
                    # 生成当前帧的空间网格 (H*W, 2)
                    spatial_grid = get_mgrid([H, W]).cuda() #xy

                    # 为所有空间点添加当前时间值
                    t_val = t_vals[i]
                    t_column = torch.full((spatial_grid.shape[0], 1), t_val).cuda()#t
                    coords = torch.cat([spatial_grid, t_column], dim=1)#xyt

                    ####################################开始使用MASK####################################
                    vesselMask = None if mask_video is None else mask_video[i].view(H * W, -1).cuda()  # 展平为(H*W, 1)
                    ####################################完成使用MASK####################################

                    # 模型推理并激活
                    epochs0=1
                    frame_output, layers, p = self.forward(coords, stage, epochs0,None, vesselMask=vesselMask) #frame_output, layers, p = self.forward(coords,stage,None)
                    # print("frame_output",frame_output.shape)
                    # print("layers:",layers)
                    # print("p",p)

                    # 调整形状为图像格式 (C, H, W)
                    frame_image = frame_output.view(H, W, 1)  # .permute(2, 0, 1)
                    # print("frame_image",frame_image.shape)

                    pred_frames.append(frame_image)
                    for id in layers_frames:
                        # if id == "f":
                        #     layers_frames[id].append(layers[id].view(H, W, 1))
                        # else:
                        #     layers_frames[id].append(layers[id])
                        layers_frames[id].append(layers[id])
                    for id in p_frames:
                        p_frames[id].append(p[id].view(H, W, 1))
            # return pred_frames, layers_frames, p_frames
                video_pre = torch.stack(pred_frames, dim=0)

                def p01(original_list):
                    l = list(map(list, zip(*original_list)))  # 交换列表的前两层
                    for i in range(len(l)):
                        for j in range(len(l[i])):
                            # print("l[i][j]:",l[i][j].shape)
                            l[i][j] = l[i][j][:,0:1].view(H, W, 1) #torch.Size([16384, 1])=>torch.Size([128, 128, 1])
                            # print(type(l[i][j]),l[i][j].shape)
                        l[i] = torch.stack(l[i], dim=0)
                    return l

                layers = {
                    # "r": p01(layers_frames["r"]),
                    # "s": p01(layers_frames["s"]),
                    # "f": torch.stack(layers_frames["f"], dim=0)
                }
                p = {
                    # "o_rigid_all": torch.stack(p_frames["o_rigid_all"], dim=0),
                    # "o_soft_all": torch.stack(p_frames["o_soft_all"], dim=0)
                }
                if self.NUM_fluid>0:
                    # layers["f"]=torch.stack(layers_frames["f"], dim=0)
                    # print(layers_frames["f"].shape)
                    # print(type(layers_frames["f"]))
                    layers["f"]=p01(layers_frames["f"]) # layers["f"]=p01(layers_frames["f"][:,0:1])
                    p["o_fluid_all"]=torch.stack(p_frames["o_fluid_all"], dim=0)
                else:
                    layers["f"]=None
                if self.NUM_rigid>0:
                    layers["r"]=p01(layers_frames["r"])
                    p["o_rigid_all"]=torch.stack(p_frames["o_rigid_all"], dim=0)
                else:
                    p["o_rigid_all"]=None
                if self.NUM_soft>0:
                    layers["s"]=p01(layers_frames["s"])
                    p["o_soft_all"]=torch.stack(p_frames["o_soft_all"], dim=0)
                    if self.useSoftMask:
                        layers["softMask"]=p01(layers_frames["o_soft_mask_list"])
                        # p["o_soft_mask_list"]=torch.stack(p_frames["o_soft_mask_list"], dim=0)
                else:
                    p["o_soft_all"]=None
                '''
                    print("video_pre",video_pre.shape)
                    print("layers[s]",layers["s"][0].shape)
                    print('p["o_soft_all"][0].shape:',p["o_soft_all"][0].shape)
                    --------------------------------------------------------------
                    video_pre torch.Size([10, 128, 128, 1])
                    layers[s] torch.Size([10, 128, 128, 1])
                    p["o_soft_all"][0].shape: torch.Size([128, 128, 1])
                '''
                end = time.time()
                minute = (end - start)/(60)
                print("完成逐帧推理:",'Inference time: %s minute' % minute)
                return video_pre, layers, p
        

    def getVideo_row(self, stage):
        print("逐行推理")
        ####################################开始使用MASK####################################
        def get_video_tensor(path):
            frames = sorted(
                [f for f in os.listdir(path) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))])

            if not frames:
                raise ValueError(f"No image files found in directory: {path}")

            video = []
            transform = self.transform if hasattr(self, 'transform') else ToTensor()

            for frame_name in frames:
                img_path = os.path.join(path, frame_name)
                img = Image.open(img_path).convert('L')
                img = transform(img)

                if img.dim() == 2:
                    img = img.unsqueeze(0)

                video.append(img)

            return torch.stack(video, 0)

        if "vesselMaskInference" in self.configFluids and self.configFluids["vesselMaskInference"]:
            mask_video = get_video_tensor(self.maskPath)
            mask_video = mask_video.cuda()
        else:
            mask_video = None
        ####################################完成使用MASK####################################

        N, C, H, W = self.v.video.size()
        # 创建空列表存储每帧预测结果
        pred_frames = []
        layers_frames = {}
        p_frames = {}

        if self.NUM_fluid > 0:
            layers_frames["f"] = []
            p_frames["o_fluid_all"] = []
        if self.NUM_rigid > 0:
            layers_frames["r"] = []
            p_frames["o_rigid_all"] = []
        if self.NUM_soft > 0:
            layers_frames["s"] = []
            p_frames["o_soft_all"] = []
            if self.useSoftMask:
                layers_frames["o_soft_mask_list"] = []

        # 生成时间轴的归一化值（-1到1）
        t_vals = torch.linspace(-1, 1, steps=N).cuda() if N > 1 else torch.zeros(1).cuda()

        # 逐帧、逐行推理
        with torch.no_grad():
            for i in range(N):
                # 为当前帧创建空容器，按行收集结果
                frame_rows = []
                frame_layers = {id: [] for id in layers_frames}
                frame_p = {id: [] for id in p_frames}

                ####################################开始使用MASK####################################
                vesselMask_frame = None if mask_video is None else mask_video[i].cuda()
                if len(vesselMask_frame.shape) == 3:  # 3通道
                    vesselMask_frame = vesselMask_frame[0]
                ####################################完成使用MASK####################################

                # 逐行处理
                for row in range(H):
                    # 生成当前行的空间网格 (W, 2)
                    y_norm = -1 + 2 * row / (H - 1) if H > 1 else 0
                    x_norm = torch.linspace(-1, 1, steps=W).cuda()
                    y_coord = torch.full((W, 1), y_norm).cuda()
                    x_coord = x_norm.view(-1, 1)
                    spatial_grid = torch.cat([x_coord, y_coord], dim=1)  # (W, 2)

                    # 为当前行添加时间值
                    t_val = t_vals[i]
                    t_column = torch.full((W, 1), t_val).cuda()
                    coords = torch.cat([spatial_grid, t_column], dim=1)  # (W, 3)

                    ####################################开始使用MASK####################################
                    vesselMask = None if vesselMask_frame is None else vesselMask_frame[row].view(W,
                                                                                                  -1).cuda()  # (W, 1)
                    ####################################完成使用MASK####################################

                    # 模型推理当前行
                    row_output, layers, p = self.forward(coords, stage, None, vesselMask=vesselMask)

                    # 收集当前行的结果
                    frame_rows.append(row_output.view(1, W, 1))  # 形状改为 (1, W, 1)

                    # 收集层的输出
                    for id in layers_frames:
                        # 根据不同的层类型处理输出
                        # print("layers[id]",len(layers[id]))
                        # print("layers[id][0]", layers[id][0].shape)
                        for imgLayerId in range(len(layers[id])):
                            # print(layers[id][imgLayerId].shape)
                            layers[id][imgLayerId]=layers[id][imgLayerId].view(1,1,1, W, 1) # [1,1,1,128,1]<=[128, 1]
                            # print(layers[id][imgLayerId].shape)
                        layers[id] = torch.cat(layers[id], dim=0) # 层数、帧数、高、宽、通道

                        # print(layers[id],layers[id].shape)
                        # print("layers[id]:",layers[id].shape)
                        frame_layers[id].append(layers[id])

                    # 收集物理量输出
                    for id in p_frames:
                        frame_p[id].append(p[id].view(1, W, 1))

                # 将当前帧的所有行合并成一帧
                frame_image = torch.cat(frame_rows, dim=0)  # (H, W, 1)
                pred_frames.append(frame_image)

                # 处理当前帧的各层输出
                for id in layers_frames:
                    layer_frame = torch.cat(frame_layers[id], dim=2)  #所有行合并
                    layers_frames[id].append(layer_frame)

                # 处理当前帧的物理量输出
                for id in p_frames:
                    p_frame = torch.cat(frame_p[id], dim=0)  # (H, W, 1)
                    p_frames[id].append(p_frame)
            for id in layers_frames:
                layers_frames[id] = torch.cat(layers_frames[id], dim=1)  # 所有帧合并 #[1, 10, 128, 128, 1]
        # 将所有帧堆叠起来
        video_pre = torch.stack(pred_frames, dim=0)

        def p01(original_list):
            """处理多物体输出的辅助函数"""
            return original_list
            # l = list(map(list, zip(*original_list)))  # 前两个维度是“图层、帧”是列表，后面的维度是张量
            # for i in range(len(l)):
            #     # for j in range(len(l[i])):
            #     #     l[i][j] = l[i][j].view(H, W, 1) #torch.Size([16384, 1])=>torch.Size([128, 128, 1])
            #     l[i] = torch.stack(l[i], dim=0)#所有帧叠加
            # return l

        # 构建最终输出字典
        layers = {}
        p = {}

        if self.NUM_fluid > 0:
            # print('layers_frames["f"]',type(layers_frames["f"]),len(layers_frames["f"]))
            # print(type(layers_frames["f"][0]))
            # print(layers_frames["f"][0].shape)
            layers["f"] = p01(layers_frames["f"])
            '''
                layers["f"] 1
                layers["f"][0] torch.Size([10, 128, 128, 1])
            '''
            p["o_fluid_all"] = torch.stack(p_frames["o_fluid_all"], dim=0)

        if self.NUM_rigid > 0:
            layers["r"] = p01(layers_frames["r"])
            p["o_rigid_all"] = torch.stack(p_frames["o_rigid_all"], dim=0)

        if self.NUM_soft > 0:
            layers["s"] = p01(layers_frames["s"])
            p["o_soft_all"] = torch.stack(p_frames["o_soft_all"], dim=0)
            if self.useSoftMask:
                layers["softMask"] = p01(layers_frames["o_soft_mask_list"])

        return video_pre, layers, p

    # def getVideo(self,stage):
    #     N, C, H, W = self.v.video.size()  # 帧数、通道数、高度、宽度
    #     # 创建空列表存储每帧预测结果
    #     pred_frames = []
    #     layers_frames = {
    #         "r": [],
    #         # "s": [],
    #         # "f": []
    #     }
    #     p_frames = {
    #         "o_rigid_all": [],
    #         # "o_soft_all": []
    #     }
    #     # 生成时间轴的归一化值（-1到1）
    #     t_vals = torch.linspace(-1, 1, steps=N).cuda() if N > 1 else torch.zeros(1).cuda()
    #     # 逐帧推理
    #     with torch.no_grad():
    #         for i in range(N):
    #             # 生成当前帧的空间网格 (H*W, 2)
    #             spatial_grid = get_mgrid([H, W]).cuda()
    #             # 为所有空间点添加当前时间值
    #             t_val = t_vals[i]
    #             t_column = torch.full((spatial_grid.shape[0], 1), t_val).cuda()
    #             coords = torch.cat([spatial_grid, t_column], dim=1)
    #             # 模型推理并激活
    #             frame_output, layers, p = self.forward(coords,stage)
    #             # 调整形状为图像格式 (C, H, W)
    #             frame_image = frame_output.view(H, W, 1)  # .permute(2, 0, 1)
    #             # print("frame_image",frame_image.shape)
    #             pred_frames.append(frame_image)
    #             for id in layers_frames:
    #                 if id == "f":
    #                     layers_frames[id].append(layers[id].view(H, W, 1))
    #                 else:
    #                     layers_frames[id].append(layers[id])
    #             for id in p_frames:
    #                 p_frames[id].append(p[id].view(H, W, 1))
    #     # return pred_frames, layers_frames, p_frames
    #         video_pre = torch.stack(pred_frames, dim=0)
    #         def p01(original_list):
    #             l = list(map(list, zip(*original_list)))  # 交换列表的前两层
    #             for i in range(len(l)):
    #                 for j in range(len(l[i])):
    #                     l[i][j] = l[i][j].view(H, W, 1)
    #                     # print(type(l[i][j]),l[i][j].shape)
    #                 l[i] = torch.stack(l[i], dim=0)
    #             return l
    #         layers = {
    #             "r": p01(layers_frames["r"]),
    #             # "s": p01(layers_frames["s"]),
    #             # "f": torch.stack(layers_frames["f"], dim=0)
    #         }
    #         p = {
    #             "o_rigid_all": torch.stack(p_frames["o_rigid_all"], dim=0),
    #             # "o_soft_all": torch.stack(p_frames["o_soft_all"], dim=0)
    #         }
    #         return video_pre, layers, p


