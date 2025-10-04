from typing import Optional, Union

import numpy as np
import plotly
import plotly.express as px
import plotly.graph_objects as go
import torch


def top_k_accuracy(y_pred: torch.Tensor, y_true: torch.Tensor, top_k: int = 1) -> torch.Tensor:
    _, predicted = y_pred.topk(k=top_k, dim=1, largest=True, sorted=True)
    correct = predicted.eq(y_true.view(-1, 1).expand_as(predicted))
    correct_topk = correct.view(-1).float().sum(0, keepdim=True)
    return correct_topk.mul_(1.0 / y_pred.size(0))


def batch_compute_similarity_transform_torch(S1, S2):
    '''
    Taken from: https://github.com/Arthur151/ROMP/blob/master/romp/lib/loss_funcs/keypoints_loss.py#L15
    Computes a similarity transform (sR, t) that takes
    a set of 3D points S1 (3 x N) closest to a set of 3D points S2,
    where R is an 3x3 rotation matrix, t 3x1 translation, s scale.
    i.e. solves the orthogonal Procrutes problem.
    '''
    transposed = False
    if S1.shape[1] != 3 and S1.shape[1] != 3:
        S1 = S1.permute(0, 2, 1)
        S2 = S2.permute(0, 2, 1)
        transposed = True
    assert (S2.shape[1] == S1.shape[1])

    # 1. Remove mean.
    mu1 = S1.mean(axis=-1, keepdims=True)
    mu2 = S2.mean(axis=-1, keepdims=True)
    X1 = S1 - mu1
    X2 = S2 - mu2
    # 2. Compute variance of X1 used for scale.
    var1 = torch.sum(X1 ** 2, dim=1).sum(dim=1)
    # 3. The outer product of X1 and X2.
    K = X1.bmm(X2.permute(0, 2, 1))
    # 4. Solution that Maximizes trace(R'K) is R=U*V', where U, V are
    # singular vectors of K.
    U, s, Vh = torch.linalg.svd(K)
    V = Vh.transpose(-2, -1)
    # Construct Z that fixes the orientation of R to get det(R)=1.
    Z = torch.eye(U.shape[1], device=S1.device).unsqueeze(0)
    Z = Z.repeat(U.shape[0], 1, 1)
    Z[:, -1, -1] *= torch.sign(torch.det(U.bmm(V.permute(0, 2, 1))))
    # Construct R.
    R = V.bmm(Z.bmm(U.permute(0, 2, 1)))
    # 5. Recover scale.
    scale = torch.cat([torch.trace(x).unsqueeze(0) for x in R.bmm(K)]) / var1
    # 6. Recover translation.
    t = mu2 - (scale.unsqueeze(-1).unsqueeze(-1) * (R.bmm(mu1)))
    # 7. Error:
    S1_hat = scale.unsqueeze(-1).unsqueeze(-1) * R.bmm(S1) + t
    if transposed:
        S1_hat = S1_hat.permute(0, 2, 1)

    return S1_hat, (scale, R, t)


def plot_3d_points(points):
    """plots 3d points with plotly"""
    points = points.squeeze(0).cpu().detach().reshape(-1, 3).numpy()
    fig = go.Figure(data=[go.Scatter3d(x=points[:, 0], y=points[:, 1], z=points[:, 2], mode='markers',
                                       marker=dict(
                                           size=2  # Specify the marker size here
                                       )
                                       )])
    fig.update_layout(scene=dict(
        aspectmode='cube',  # 1:1:1 aspect ratio
        aspectratio=dict(x=1, y=1, z=1)  # Ratio for each axis
    ))
    fig.show()


def compute_pa_mpjpe(pred, gt):
    """
    Compute the Procrustes Aligned Mean Per Joint Position Error (PA-MPJPE).
    pred and gt are tensors of shape (n, 3), where n is the number of joints.
    """
    # Align the predicted joints to the ground truth
    pred_aligned, _ = batch_compute_similarity_transform_torch(pred, gt)

    # plot_3d_points(pred)
    # plot_3d_points(pred_aligned)
    # plot_3d_points(gt)

    # Compute the MPJPE
    errors = torch.norm(pred_aligned - gt, dim=-1)
    pa_mpjpe = errors.mean()

    return pa_mpjpe


def get_plotly_confusion_figure(confusion_matrix: torch.tensor, label_to_name: Union[dict, None] = None,
                                normalize: bool = False) -> plotly.graph_objs.Figure:
    confusion_matrix = confusion_matrix.cpu().numpy()

    # Replace nan values with 0
    confusion_matrix = np.nan_to_num(confusion_matrix)

    if normalize:
        confusion_matrix = confusion_matrix / confusion_matrix.sum(axis=1, keepdims=True)

    if label_to_name is None:
        label_to_name = {str(i): str(i) for i in range(confusion_matrix.shape[0])}
    labels = [label_to_name[key] for key in sorted(label_to_name.keys())][:confusion_matrix.shape[0]]

    fig = px.imshow(
        confusion_matrix,
        labels=dict(x="Predicted value", y="Real value", color="Normalized Count"),
        x=labels,
        y=labels,
        text_auto=".2f",  # Automatically add text
        color_continuous_scale='Blues',
    )

    # Adjust layout for readability
    fig.update_layout(
        xaxis=dict(side="bottom"),
        margin=dict(t=50, l=200, b=50),
        coloraxis_showscale=False,
        font=dict(  # Setting font properties
            family="Raleway",  # Font family
            size=12,
        )
    )

    # make x axis show up on top
    fig.update_xaxes(side="top")

    return fig


NAME_TO_LABEL_BABEL = {
    "walk": 0,
    "stand": 1,
    "hand movements": 2,
    "turn": 3,
    "interact with/use object": 4,
    "arm movements": 5,
    "t pose": 6,
    "step": 7,
    "backwards movement": 8,
    "raising body part": 9,
    "look": 10,
    "touch object": 11,
    "leg movements": 12,
    "forward movement": 13,
    "circular movement": 14,
    "stretch": 15,
    "jump": 16,
    "touching body part": 17,
    "sit": 18,
    "place something": 19,
    "take/pick something up": 20,
    "run": 21,
    "bend": 22,
    "throw": 23,
    "foot movements": 24,
    "a pose": 25,
    "stand up": 26,
    "lowering body part": 27,
    "sideways movement": 28,
    "move up/down incline": 29,
    "action with ball": 30,
    "kick": 31,
    "gesture": 32,
    "head movements": 33,
    "jog": 34,
    "grasp object": 35,
    "waist movements": 36,
    "lift something": 37,
    "knee movement": 38,
    "wave": 39,
    "move something": 40,
    "swing body part": 41,
    "catch": 42,
    "dance": 43,
    "lean": 44,
    "greet": 45,
    "poses": 46,
    "touching face": 47,
    "sports move": 48,
    "exercise/training": 49,
    "clean something": 50,
    "punch": 51,
    "squat": 52,
    "scratch": 53,
    "hop": 54,
    "play sport": 55,
    "stumble": 56,
    "crossing limbs": 57,
    "perform": 58,
    "martial art": 59,
    "balance": 60,
    "kneel": 61,
    "shake": 62,
    "grab body part": 63,
    "clap": 64,
    "crouch": 65,
    "spin": 66,
    "upper body movements": 67,
    "knock": 68,
    "adjust": 69,
    "crawl": 70,
    "twist": 71,
    "move back to original position": 72,
    "bow": 73,
    "hit": 74,
    "touch ground": 75,
    "shoulder movements": 76,
    "telephone call": 77,
    "grab person": 78,
    "play instrument": 79,
    "tap": 80,
    "spread": 81,
    "skip": 82,
    "rolling movement": 83,
    "jump rope": 84,
    "play catch": 85,
    "drink": 86,
    "evade": 87,
    "support": 88,
    "point": 89,
    "side to side movement": 90,
    "stop": 91,
    "protect": 92,
    "wrist movements": 93,
    "stances": 94,
    "wait": 95,
    "shuffle": 96,
    "lunge": 97,
    "communicate (vocalise)": 98,
    "jumping jacks": 99,
    "rub": 100,
    "dribble": 101,
    "swim": 102,
    "sneak": 103,
    "to lower a body part": 104,
    "misc. abstract action": 105,
    "mix": 106,
    "limp": 107,
    "sway": 108,
    "slide": 109,
    "cartwheel": 110,
    "press something": 111,
    "shrug": 112,
    "open something": 113,
    "leap": 114,
    "trip": 115,
    "golf": 116,
    "move misc. body part": 117,
    "get injured": 118,
    "sudden movement": 119,
    "duck": 120,
    "flap": 121,
    "salute": 122,
    "stagger": 123,
    "draw": 124,
    "tie": 125,
    "eat": 126,
    "style hair": 127,
    "relax": 128,
    "pray": 129,
    "flip": 130,
    "shivering": 131,
    "interact with rope": 132,
    "march": 133,
    "zombie": 134,
    "check": 135,
    "wiggle": 136,
    "bump": 137,
    "give something": 138,
    "yoga": 139,
    "mime": 140,
    "wobble": 141,
    "release": 142,
    "wash": 143,
    "stroke": 144,
    "rocking movement": 145,
    "swipe": 146,
    "strafe": 147,
    "hang": 148,
    "flail arms": 149
}
LABEL_TO_NAME_BABEL = {v: k for k, v in NAME_TO_LABEL_BABEL.items()}


def plot_non_zero_points_with_gradient(positions):
    """
    Plot a set of 3D position vectors with a color gradient from the first to the last point,
    excluding any points that are exactly [0, 0, 0].

    Parameters:
    positions: numpy.ndarray of shape (N, 3) - A batch of N 3D position vectors.
    """
    # Convert positions to a NumPy array if not already
    positions = np.array(positions)

    # Filter out [0, 0, 0] points
    non_zero_positions = positions[~np.all(positions == np.array([0, 0, 0]), axis=1)]

    # Generate a sequence of indices to use for the color scale
    indices = np.linspace(0, 1, len(non_zero_positions))

    # Create the 3D scatter plot
    fig = go.Figure(data=[go.Scatter3d(
        x=non_zero_positions[:, 0],
        y=non_zero_positions[:, 1],
        z=non_zero_positions[:, 2],
        mode='markers',
        marker=dict(
            size=5,
            color=indices,  # Use indices for color scale
            colorbar=dict(title='Point Index'),
            colorscale='Viridis',  # This is a gradient colorscale
            opacity=0.8
        )
    )])

    axis_length = 1.0

    # Axes definitions (X, Y, Z)
    axes = {
        'x': {'color': 'red', 'vec': [axis_length, 0, 0]},
        'y': {'color': 'green', 'vec': [0, axis_length, 0]},
        'z': {'color': 'blue', 'vec': [0, 0, axis_length]}
    }

    # Add axes as lines
    for k, v in axes.items():
        fig.add_trace(go.Scatter3d(
            x=[0, v['vec'][0]],
            y=[0, v['vec'][1]],
            z=[0, v['vec'][2]],
            mode='lines',
            line=dict(color=v['color'], width=5),
            name=f'{k}-axis'
        ))

        # Adding cones to indicate arrow direction (axes)
        fig.add_trace(go.Cone(
            x=[v['vec'][0]],
            y=[v['vec'][1]],
            z=[v['vec'][2]],
            u=[v['vec'][0]],
            v=[v['vec'][1]],
            w=[v['vec'][2]],
            sizemode="absolute",
            sizeref=0.1,
            anchor="tip",
            showscale=False,
            colorscale=[[0, v['color']], [1, v['color']]]
        ))

    # Update plot layout
    fig.update_layout(
        title="3D Scatter Plot of Non-Zero Position Vectors with Gradient",
        scene=dict(
            xaxis_title='X Axis',
            yaxis_title='Y Axis',
            zaxis_title='Z Axis'
        ),
        margin=dict(l=0, r=0, b=0, t=30)
    )

    # Show the plot
    fig.show()


def plot_multiple_traces_with_axes(traces, unit_vecs: Optional[np.ndarray] = None):
    """
    Plot a list of 3D position vector traces with a color gradient for each trace,
    excluding any points that are exactly [0, 0, 0], and adding coordinate axes at the origin,
    using Plotly.
    
    Parameters:
    traces: list of numpy.ndarray, each of shape (N, 3) - A list containing batches of 3D position vectors.
    """
    fig = go.Figure()

    # Common colormap
    color_map = 'Viridis'

    for i, positions in enumerate(traces):
        positions = np.array(positions)
        non_zero_positions = positions[~np.all(positions == np.array([0, 0, 0]), axis=1)]
        indices = np.linspace(0, 1, len(non_zero_positions))

        fig.add_trace(go.Scatter3d(
            x=non_zero_positions[:, 0],
            y=non_zero_positions[:, 1],
            z=non_zero_positions[:, 2],
            mode='markers',
            marker=dict(
                size=5,
                color=indices,  # Each trace uses a gradient based on its index sequence
                colorscale=color_map,
                opacity=0.8,
                showscale=(i == 0),  # Only show scale for the first trace to avoid clutter
            ),
            name=f'Trace {i + 1}'
        ))

    # Length of the axes
    axis_length = 1.0

    if unit_vecs is not None:
        for k, unit_vec in enumerate(unit_vecs):
            unit_vec = unit_vec.squeeze(0)
            # Normalize the unit vector
            unit_vec = unit_vec / np.linalg.norm(unit_vec)
            color = ['red', 'green', 'blue'][k % 3]
            fig.add_trace(go.Scatter3d(
                x=[0, unit_vec[0]],
                y=[0, unit_vec[1]],
                z=[0, unit_vec[2]],
                mode='lines',
                line=dict(color=color, width=5),
                name='Unit Vector'
            ))

    # Axes definitions (X, Y, Z)
    axes = {
        'x': {'color': 'red', 'vec': [axis_length, 0, 0]},
        'y': {'color': 'green', 'vec': [0, axis_length, 0]},
        'z': {'color': 'blue', 'vec': [0, 0, axis_length]}
    }

    # Add axes as lines
    for k, v in axes.items():
        fig.add_trace(go.Scatter3d(
            x=[0, v['vec'][0]],
            y=[0, v['vec'][1]],
            z=[0, v['vec'][2]],
            mode='lines',
            line=dict(color=v['color'], width=5),
            name=f'{k}-axis'
        ))

        # Adding cones to indicate arrow direction (axes)
        fig.add_trace(go.Cone(
            x=[v['vec'][0]],
            y=[v['vec'][1]],
            z=[v['vec'][2]],
            u=[v['vec'][0]],
            v=[v['vec'][1]],
            w=[v['vec'][2]],
            sizemode="absolute",
            sizeref=0.1,
            anchor="tip",
            showscale=False,
            colorscale=[[0, v['color']], [1, v['color']]]
        ))

    # Update plot layout
    fig.update_layout(
        title="3D Scatter Plot of Multiple Non-Zero Position Vector Traces with Gradient and Coordinate Axes",
        scene=dict(
            xaxis_title='X Axis',
            yaxis_title='Y Axis',
            zaxis_title='Z Axis',
            xaxis=dict(range=[-1, 1], autorange=False),
            yaxis=dict(range=[-1, 1], autorange=False),
            zaxis=dict(range=[-1, 1], autorange=False),
            aspectmode='cube',
            camera=dict(
                eye=dict(x=2, y=2, z=2)
            )
        ),
        coloraxis_showscale=False,

        legend_title_text='Traces',
        margin=dict(l=0, r=0, b=0, t=30)
    )

    # Show the plot
    fig.show()
