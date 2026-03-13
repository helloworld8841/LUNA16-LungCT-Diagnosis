from __future__ import print_function, division
import SimpleITK as sitk
import numpy as np
import os
from glob import glob
import pandas as pd

tqdm = lambda x: x  # 简单的进度条占位


def load_itkfilewithtrucation(filename, upper=200, lower=-200):
    """
    加载mhd文件，截断HU值范围并归一化到0-255
    :param filename: 文件路径
    :param upper: 截断上限
    :param lower: 截断下限
    :return: 处理后的SimpleITK图像
    """
    # 1. 读取图像并转为float32
    srcitkimage = sitk.Cast(sitk.ReadImage(filename), sitk.sitkFloat32)
    srcitkimagearray = sitk.GetArrayFromImage(srcitkimage)
    # 截断超出范围的值
    srcitkimagearray[srcitkimagearray > upper] = upper
    srcitkimagearray[srcitkimagearray < lower] = lower
    # 2. 重建图像并保留原空间信息
    sitktructedimage = sitk.GetImageFromArray(srcitkimagearray)
    sitktructedimage.SetSpacing(srcitkimage.GetSpacing())
    sitktructedimage.SetOrigin(srcitkimage.GetOrigin())
    # 3. 归一化到0-255
    rescalFilt = sitk.RescaleIntensityImageFilter()
    rescalFilt.SetOutputMaximum(255)
    rescalFilt.SetOutputMinimum(0)
    itkimage = rescalFilt.Execute(sitk.Cast(sitktructedimage, sitk.sitkFloat32))
    return itkimage


def get_cube_from_img(img3d, center, block_size):
    """
    从三维图像中提取指定大小的立方体区域，处理边界
    :param img3d: 三维数组 (z, y, x)
    :param center: 中心体素坐标 [z, y, x]
    :param block_size: 立方体边长
    :return: 提取的立方体数组
    """
    center_z, center_y, center_x = center
    half = block_size // 2

    # 计算起始坐标并确保不越界
    start_x = max(center_x - half, 0)
    if start_x + block_size > img3d.shape[2]:
        start_x = img3d.shape[2] - block_size
    start_y = max(center_y - half, 0)
    if start_y + block_size > img3d.shape[1]:
        start_y = img3d.shape[1] - block_size
    start_z = max(center_z - half, 0)
    if start_z + block_size > img3d.shape[0]:
        start_z = img3d.shape[0] - block_size

    start_z, start_y, start_x = int(start_z), int(start_y), int(start_x)
    roi = img3d[start_z:start_z + block_size, start_y:start_y + block_size, start_x:start_x + block_size]
    return roi


def get_filename(file_list, case):
    """精确匹配文件名（不带扩展名）与系列UID"""
    for f in file_list:
        if os.path.basename(f) == case:  # 精确比较文件名
            return f
    return None


def get_node_classify():
    # 输出分类样本的尺寸
    classify_size = 48

    # 使用原始字符串或正斜杠避免转义问题
    luna_path = r"G:\Data\LIDC\LUNA16\LUNA16\src/"
    output_path = r"G:\Data\LIDC\LUNA16\classification/"  # 修正拼写
    luna_csv_path = r"G:\Data\LIDC\LUNA16"

    # 读取候选结节CSV
    df_node = pd.read_csv(os.path.join(luna_csv_path, "CSVFILES", "candidates.csv"))

    for subsetindex in range(10):
        luna_subset_path = os.path.join(luna_path, f"subset{subsetindex}")  # 自动处理分隔符
        file_list = glob(os.path.join(luna_subset_path, "*.mhd"))

        # 获取不带扩展名的文件名列表，用于匹配
        file_list_basename = [os.path.splitext(os.path.basename(f))[0] for f in file_list]

        # 为每个候选结节匹配对应的文件
        df_node["file"] = df_node["seriesuid"].map(lambda uid: get_filename(file_list_basename, uid))
        df_node = df_node.dropna()  # 删除无法匹配的行

        # 遍历当前子集的每个.mhd文件
        for fcount, img_file in enumerate(tqdm(file_list)):
            # 获取当前文件的所有候选结节
            mini_df = df_node[df_node["file"] == os.path.splitext(os.path.basename(img_file))[0]]

            if mini_df.shape[0] > 0:
                # 直接使用img_file（已包含完整路径和.mhd）
                itk_img = load_itkfilewithtrucation(img_file, 600, -1000)
                img_array = sitk.GetArrayFromImage(itk_img)
                origin = np.array(itk_img.GetOrigin())
                spacing = np.array(itk_img.GetSpacing())

                index = 0  # 当前文件中候选结节序号
                for node_idx, cur_row in mini_df.iterrows():
                    node_x = cur_row["coordX"]
                    node_y = cur_row["coordY"]
                    node_z = cur_row["coordZ"]
                    label = cur_row["class"]

                    # 物理坐标转体素坐标
                    center = np.array([node_x, node_y, node_z])
                    v_center = np.rint((center - origin) / spacing)

                    # 转换为数组维度顺序 [z, y, x]
                    v_center = np.array([v_center[2], v_center[1], v_center[0]])

                    # 提取立方体
                    node_cube = get_cube_from_img(img_array, v_center, classify_size)
                    node_cube = node_cube.astype(np.uint8)  # 确保赋值

                    # 根据标签保存到对应文件夹
                    label_dir = "1" if label == 1 else "0"
                    save_dir = os.path.join(output_path, label_dir)
                    os.makedirs(save_dir, exist_ok=True)

                    filename = f"{subsetindex}_{fcount}_{index}.npy"
                    np.save(os.path.join(save_dir, filename), node_cube)

                    index += 1


if __name__ == "__main__":
    get_node_classify()