import numpy as np
import numba as nb
from collections import namedtuple
import matplotlib
import matplotlib.pyplot as plt, matplotlib as mpl
import matplotlib.colors as mcolors

import shapely as shp
from shapely.prepared import prep
from scipy.spatial import KDTree
from scipy.spatial.distance import cdist

exploration_result=namedtuple("exp_res", ["scores", "heatmap", "distances"])
exploration_result_time=namedtuple("exp_res_time", ["scores", "scores_time", "heatmap", "distances"])

class area:
    
    def __init__(self, vertices=None, bbox=None):

        if vertices is not None:
            assert len(vertices)>2
            self.vertices=np.array(vertices)
            self.bbox=np.array([self.vertices.min(0), self.vertices.max(0)])
            
            # create polygon
            poly=shp.geometry.Polygon(self.vertices)
            assert poly.is_valid
            self.area=poly.area
            self.polygon=prep(poly)



        elif bbox is not None:
            assert len(bbox)==2
            self.bbox=np.array(bbox)
            self.bbox=np.array([self.bbox.min(0), self.bbox.max(0)])
            self.vertices=np.array(([self.bbox[0], [self.bbox[0,0],self.bbox[1,1]], self.bbox[1], [self.bbox[1,0], self.bbox[0,1]]]))

            # create polygon
            poly=shp.geometry.box(self.bbox[0,0], self.bbox[0,1], self.bbox[1,0], self.bbox[1,1])
            assert poly.is_valid
            self.area=(self.bbox[1,0]-self.bbox[0,0])*(self.bbox[1,1]-self.bbox[0,1])
            self.polygon=prep(poly)

        else:
            raise ValueError("initialise area either with vertices or bbox")



class exploration:
    def __init__(self, aoi, aom=None, lin_norm=False):

        if aoi==None:
            raise ValueError("aoi is missing...")
        
        self.aoi=aoi

        if aom==None:
            self.aom=aoi
        else:
            self.aom=aom
        
        self.mesh=None

        if lin_norm:
            self.norm_fun=lambda x, x_max: np.clip(1-x/x_max, 0., 1.)            
        else:
            self.norm_fun=lambda x, x_max: np.clip(x**2/x_max**2 -2*x/x_max +1, 0., 1.)



    def compute_mesh(self, grid_spacing=None, data=None):
        if self.mesh is not None:
            print("overwriting existing mesh grid...")

        # user input
        if grid_spacing is not None:
            self.grid_spacing=grid_spacing

        # from data statistics
        elif data is not None:
            assert data.ndim==3 and data.shape[-1]==2

            dst_distr=np.sqrt(np.diff(data[:, :, 0], axis=1)**2 + np.diff(data[:, :, 1], axis=1)**2).flatten()
            Q1 = np.percentile(dst_distr, 25)
            Q3 = np.percentile(dst_distr, 75)
            IQR = Q3 - Q1
            upper_fence = Q3 + 1.5 * IQR

            self.grid_spacing=min(dst_distr.max(), upper_fence)
            
            print(f"[autogrid] using {self.grid_spacing:.2f} as uniform grid spacing")

        else:
            raise ValueError("pass either a user-input grid spacing or data")
        
        # compute mesh
        x, y=np.meshgrid(np.arange(self.aoi.bbox[0,0]+self.grid_spacing/2, self.aoi.bbox[1,0], self.grid_spacing), np.arange(self.aoi.bbox[0,1]+self.grid_spacing/2, self.aoi.bbox[1,1], self.grid_spacing)) 
        self.mesh=np.c_[x.ravel(), y.ravel()]

        # filter mesh points outside polygon
        valid_points_mesh=self.aoi.polygon.contains(shp.points(self.mesh))
        self.mesh = self.mesh[valid_points_mesh]

        if len(self.mesh)==0:
            print("warning! no mesh points inside the area of interest")


        # compute normalization coefficients
        self.norm_coeff_spex=cdist(self.aom.vertices, self.mesh).mean(1).max()
        self.norm_coeff_heat=cdist(self.aom.vertices, self.aoi.vertices).max()


    

    def score(self, trajectory, norm_heatmap=True):

        assert trajectory.ndim==3 and trajectory.shape[-1]==2

        if self.mesh is None:
            print("no mesh defined... using autogrid")
            self.compute_mesh(data=trajectory)
        
        def _f(mesh, trajectory, trajectory_mask):
            D=np.full((trajectory.shape[0], mesh.shape[0]), np.inf, np.float32)

            for t in range(trajectory.shape[0]):
                tree=KDTree(trajectory[t][trajectory_mask[t]])
                D[t], _= tree.query(mesh, k=1, workers=-1)

            return D


        mask=self.aom.polygon.contains(shp.points(trajectory))

        if np.any(np.all(~mask, axis=1)):
            print("warning! some trajectories are outside the area of motion")

        D=_f(self.mesh, trajectory, mask)
        
        return exploration_result(self.norm_fun(D.mean(1), self.norm_coeff_spex), self.norm_fun(D, self.norm_coeff_heat), D)


    def score_time(self, trajectory, norm_heatmap=True):

        assert trajectory.ndim==3 and trajectory.shape[-1]==2

        if self.mesh is None:
            print("no mesh found... using autogrid")
            self.compute_mesh(data=trajectory)


        @nb.njit(parallel=True)
        def _f(mesh, trajectory, trajectory_mask):
            D=np.full((trajectory.shape[0], mesh.shape[0]), np.inf, np.float32)
            D_time=np.zeros((trajectory.shape[0], trajectory.shape[1]), np.float32)

            for t in nb.prange(trajectory.shape[0]):
                for z in nb.prange(trajectory.shape[1]):
                    if trajectory_mask[t,z]:
                        for i in nb.prange(mesh.shape[0]):
                            curr_norm=np.sqrt((trajectory[t,z,0]-mesh[i,0])**2+(trajectory[t,z,1]-mesh[i,1])**2)
                            if curr_norm<D[t,i]:
                                D[t,i]=curr_norm
                    
                    D_time[t,z]=D[t,:].mean()

            return D, D_time

        mask=self.aom.polygon.contains(shp.points(trajectory))
        
        if np.any(np.all(~mask, axis=1)):
            print("warning! some trajectories are outside the area of motion")

        D, D_time=_f(self.mesh, trajectory, mask)
        
        return exploration_result_time(self.norm_fun(D.mean(1), self.norm_coeff_spex), self.norm_fun(D_time, self.norm_coeff_spex), self.norm_fun(D, self.norm_coeff_heat), D)


    def plot_trajectory(self, trajectory, i=0, aom_padding=0.1):

        fig=plt.figure(figsize=(2.6,2.6), dpi=300)
        matplotlib.rcParams.update({'font.size': 7})

        cmap = plt.get_cmap('Blues')
        colors = cmap(np.linspace(0.3, 1, cmap.N))

        plt.scatter(trajectory[i, :, 0], trajectory[i, :, 1], c=np.arange(trajectory.shape[1]), s=1, cmap=mcolors.ListedColormap(colors))
        plt.grid(alpha=0.5)

        plt.gca().set_aspect('equal')
        
        x_pad=aom_padding*abs(self.aom.bbox[1,0]-self.aom.bbox[0,0])
        y_pad=aom_padding*abs(self.aom.bbox[1,1]-self.aom.bbox[0,1])
        plt.xlim(self.aom.bbox[0,0]-x_pad, self.aom.bbox[1,0]+x_pad)
        plt.ylim(self.aom.bbox[0,1]-y_pad, self.aom.bbox[1,1]+y_pad)



    def plot_time(self, res, i=0, timesamples=None, x_label="time"):

        fig=plt.figure(figsize=(2.6,2.6), dpi=300)
        matplotlib.rcParams.update({'font.size': 7})

        if timesamples is None:
            timesamples=np.arange(res.scores_time.shape[1])
        
        plt.plot(timesamples, res.scores_time[i], c='r')
        plt.xlabel(x_label)
        plt.ylabel("sp.ex score")
        plt.ylim([0,1])
        plt.grid(alpha=0.5)


    def plot_heatmap(self, res, trajectory, i=0, aom_padding=0.1, title=""):

        fig=plt.figure(figsize=(2.6,2.6), dpi=300)
        matplotlib.rcParams.update({'font.size': 7})

        cmap = plt.get_cmap('Blues')
        colors = cmap(np.linspace(0.3, 1, cmap.N))
                    
        plt.scatter(x=self.mesh[:,0], y=self.mesh[:,1], c=res.heatmap[i,:], s=self.grid_spacing, cmap=mpl.colormaps['jet'], norm=mcolors.Normalize(vmin=0, vmax=1))

        if title!="" and title is not None:
            plt.gca().set_title(title, pad=10)

        cbar=plt.colorbar(fraction=0.045, pad=0.05)
        cbar.set_label("exploration")
        
        plt.scatter(trajectory[i, :, 0], trajectory[i, :, 1], c=np.arange(trajectory.shape[1]), s=.5, cmap=mcolors.ListedColormap(colors))

        plt.gca().set_aspect('equal')
        
        x_pad=aom_padding*abs(self.aom.bbox[1,0]-self.aom.bbox[0,0])
        y_pad=aom_padding*abs(self.aom.bbox[1,1]-self.aom.bbox[0,1])
        plt.xlim(self.aom.bbox[0,0]-x_pad, self.aom.bbox[1,0]+x_pad)
        plt.ylim(self.aom.bbox[0,1]-y_pad, self.aom.bbox[1,1]+y_pad)
