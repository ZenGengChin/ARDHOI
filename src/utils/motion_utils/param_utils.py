import numpy as np

# Define a kinematic tree for the skeletal struture
kit_kinematic_chain = [[0, 11, 12, 13, 14, 15], [0, 16, 17, 18, 19, 20], [0, 1, 2, 3, 4], [3, 5, 6, 7], [3, 8, 9, 10]]

kit_raw_offsets = np.array(
    [
        [0, 0, 0],
        [0, 1, 0],
        [0, 1, 0],
        [0, 1, 0],
        [0, 1, 0],
        [1, 0, 0],
        [0, -1, 0],
        [0, -1, 0],
        [-1, 0, 0],
        [0, -1, 0],
        [0, -1, 0],
        [1, 0, 0],
        [0, -1, 0],
        [0, -1, 0],
        [0, 0, 1],
        [0, 0, 1],
        [-1, 0, 0],
        [0, -1, 0],
        [0, -1, 0],
        [0, 0, 1],
        [0, 0, 1]
    ]
)

t2m_raw_offsets = np.array([[0,0,0],
                           [1,0,0],
                           [-1,0,0],
                           [0,1,0],
                           [0,-1,0],
                           [0,-1,0],
                           [0,1,0],
                           [0,-1,0],
                           [0,-1,0],
                           [0,1,0],
                           [0,0,1],
                           [0,0,1],
                           [0,1,0],
                           [1,0,0],
                           [-1,0,0],
                           [0,0,1],
                           [0,-1,0],
                           [0,-1,0],
                           [0,-1,0],
                           [0,-1,0],
                           [0,-1,0],
                           [0,-1,0]])

t2m_kinematic_chain = [[0, 2, 5, 8, 11], [0, 1, 4, 7, 10], [0, 3, 6, 9, 12, 15], [9, 14, 17, 19, 21], [9, 13, 16, 18, 20]]
t2m_left_hand_chain = [[20, 22, 23, 24], [20, 34, 35, 36], [20, 25, 26, 27], [20, 31, 32, 33], [20, 28, 29, 30]]
t2m_right_hand_chain = [[21, 43, 44, 45], [21, 46, 47, 48], [21, 40, 41, 42], [21, 37, 38, 39], [21, 49, 50, 51]]

lower_body_kinematic_chain = [[0, 2, 5, 8, 11].reverse(), [0, 1, 4, 7, 10].reverse()]
upper_body_kinematic_chain = [[0, 3, 6, 9, 12, 15], [9, 14, 17, 19, 21], [9, 13, 16, 18, 20]]

BODYMODEL_OFFSET = [0, -0.13, -0.03]

t2m_full_chain = t2m_kinematic_chain + t2m_left_hand_chain + t2m_right_hand_chain


kit_tgt_skel_id = '03950'

t2m_tgt_skel_id = '000021'





SMPLX_JOINT_NAMES = [
    "pelvis",
    "left_hip",
    "right_hip",
    "spine1",
    "left_knee",
    "right_knee",
    "spine2",
    "left_ankle",
    "right_ankle",
    "spine3",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "nose",
    "right_eye",
    "left_eye",
    "left_index1",
    "left_index2",
    "left_index3",
    "left_middle1",
    "left_middle2",
    "left_middle3",
    "left_pinky1",
    "left_pinky2",
    "left_pinky3",
    "left_ring1",
    "left_ring2",
    "left_ring3",
    "left_thumb1",
    "left_thumb2",
    "left_thumb3",
    "right_index1",
    "right_index2",
    "right_index3",
    "right_middle1",
    "right_middle2",
    "right_middle3",
    "right_pinky1",
    "right_pinky2",
    "right_pinky3",
    "right_ring1",
    "right_ring2",
    "right_ring3",
    "right_thumb1",
    "right_thumb2",
    "right_thumb3",
]



SMPLH_JOINT_NAMES = [
    "pelvis",
    "left_hip",
    "right_hip",
    "spine1",
    "left_knee",
    "right_knee",
    "spine2",
    "left_ankle",
    "right_ankle",
    "spine3",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_index1",
    "left_index2",
    "left_index3",
    "left_middle1",
    "left_middle2",
    "left_middle3",
    "left_pinky1",
    "left_pinky2",
    "left_pinky3",
    "left_ring1",
    "left_ring2",
    "left_ring3",
    "left_thumb1",
    "left_thumb2",
    "left_thumb3",
    "right_index1",
    "right_index2",
    "right_index3",
    "right_middle1",
    "right_middle2",
    "right_middle3",
    "right_pinky1",
    "right_pinky2",
    "right_pinky3",
    "right_ring1",
    "right_ring2",
    "right_ring3",
    "right_thumb1",
    "right_thumb2",
    "right_thumb3",
]



SMPL_22_JOINT_NAMES = [
    "pelvis",
    "left_hip",
    "right_hip",
    "spine1",
    "left_knee",
    "right_knee",
    "spine2",
    "left_ankle",
    "right_ankle",
    "spine3",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    # "left_hand",
    # "right_hand"
]





relax_hand_pose = [0.11167845129966736, 0.04289207234978676, -0.41644084453582764, 
                   0.10881128907203674, -0.06598565727472305, -0.756219744682312, 
                   -0.0963931530714035, -0.09091583639383316, -0.18845966458320618, 
                   -0.11809506267309189, 0.050943851470947266, -0.5295845866203308, 
                   -0.14369848370552063, 0.055241718888282776, -0.704857349395752,
                   -0.019182899966835976, -0.0923367589712143, -0.3379131853580475, 
                   -0.45703303813934326, -0.1962839663028717, -0.6254575848579407, 
                   -0.21465237438678741, -0.06599827855825424, -0.5068942308425903, 
                   -0.36972442269325256, -0.0603446289896965, -0.07949023693799973, 
                   -0.14186954498291016, -0.08585254102945328, -0.6355276107788086,
                   -0.3033415675163269, -0.05788097903132439, -0.6313892006874084, 
                   -0.17612087726593018, -0.13209305703639984, -0.3733545243740082, 
                   0.850964367389679, 0.2769227623939514, -0.09154807031154633, 
                   -0.4998386800289154, 0.026556432247161865, 0.052880801260471344, 
                   0.5355585217475891, 0.045960985124111176, -0.27735769748687744, 
                   0.11167845129966736, -0.04289207234978676, 0.41644084453582764, 
                   0.10881128907203674, 0.06598565727472305, 0.756219744682312, 
                   -0.0963931530714035, 0.09091583639383316, 0.18845966458320618, 
                   -0.11809506267309189, -0.050943851470947266, 0.5295845866203308, 
                   -0.14369848370552063, -0.055241718888282776, 0.704857349395752, 
                   -0.019182899966835976, 0.0923367589712143, 0.3379131853580475, 
                   -0.45703303813934326, 0.1962839663028717, 0.6254575848579407, 
                   -0.21465237438678741, 0.06599827855825424, 0.5068942308425903, 
                   -0.36972442269325256, 0.0603446289896965, 0.07949023693799973, 
                   -0.14186954498291016, 0.08585254102945328, 0.6355276107788086, 
                   -0.3033415675163269, 0.05788097903132439, 0.6313892006874084, 
                   -0.17612087726593018, 0.13209305703639984, 0.3733545243740082, 
                   0.850964367389679, -0.2769227623939514, 0.09154807031154633, 
                   -0.4998386800289154, -0.026556432247161865, -0.052880801260471344, 
                   0.5355585217475891, -0.045960985124111176, 0.27735769748687744]
# (30, )