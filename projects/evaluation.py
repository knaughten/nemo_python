import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import glob
import cmocean
import os
import gsw
import calendar
import getpass
from ..utils import select_bottom, distance_along_transect, moving_average, polar_stereo, latlon_name, xy_name, dz_name, time_in_years
from ..constants import deg_string, gkg_string, transect_amundsen, months_per_year, region_names, adusumilli_melt, adusumilli_std, transport_obs, transport_std, region_edges, rEarth, deg2rad, zhou_TS, zhou_TS_std, rho_ice, rho_fw, sec_per_year, line_colours
from ..plots import circumpolar_plot, finished_plot, plot_ts_distribution, plot_transect, timeseries_by_expt
from ..plot_utils import set_colours, latlon_axis, get_extend, round_to_decimals, default_colours
from ..interpolation import interp_latlon_cf, interp_latlon_cf_blocks, interp_grid
from ..file_io import read_schmidtko, read_woa, read_dutrieux, read_zhou, find_files_in_range
from ..grid import extract_var_region, transect_coords_from_latlon_waypoints, region_mask, build_shelf_mask
from ..timeseries import update_simulation_timeseries, overwrite_file

time_coder = xr.coders.CFDatetimeCoder(use_cftime=True)
# Option needed for MO only
if getpass.getuser() == "kaitlin.naughten":
    xr.set_options(use_new_combine_kwarg_defaults=True)

# Compare the bottom temperature and salinity in NEMO (time-averaged over the given xarray Dataset) to observations: Schmidtko on the continental shelf, World Ocean Atlas 2018 in the deep ocean.
def bottom_TS_vs_obs (nemo, time_ave=True,
                      schmidtko_file='/gws/ssde/j25b/terrafirma/kaight/input_data/schmidtko_TS.txt', 
                      woa_files='/gws/ssde/j25b/terrafirma/kaight/input_data/WOA18/woa18_decav_*00_04.nc', 
                      nemo_mesh='/gws/ssde/j25b/anthrofail/birgal/NEMO_AIS/bathymetry/mesh_mask-20260121.nc',
                      fig_name=None, amundsen=False, dpi=None, return_fig=False):

    obs = read_schmidtko(schmidtko_file=schmidtko_file, eos='teos10')
    woa = read_woa(woa_files=woa_files, eos='teos10')

    # Regrid to the NEMO grid
    obs_interp = interp_latlon_cf(obs, nemo, method='bilinear')
    woa_interp = interp_latlon_cf(woa, nemo, method='bilinear')
    # Now combine them, giving precedence to the Schmidtko obs where both datasets exist
    obs_plot = xr.where(obs_interp.isnull(), woa_interp, obs_interp)

    # Select the NEMO variables we need and time-average
    if time_ave:
        nemo_plot = xr.Dataset({'temp':nemo['sbt'], 'salt':nemo['sbs']}).mean(dim='time_counter')
    else:
        nemo_plot = xr.Dataset({'temp':nemo['sbt'], 'salt':nemo['sbs']})
    nemo_plot = nemo_plot.rename({'x_grid_T_inner':'x', 'y_grid_T_inner':'y'})
    # Apply NEMO land mask to both
    nemo_plot = nemo_plot.where(nemo_plot['temp']!=0)
    obs_plot = obs_plot.where(nemo_plot['temp'].notnull()*obs_plot.notnull())
    obs_plot = obs_plot.where(nemo_plot['temp']!=0)
    nemo_plot = nemo_plot.where(nemo_plot['temp']!=0)
    # Get difference from obs
    bias = nemo_plot - obs_plot

    if amundsen:
       import cartopy.crs as ccrs
    
       nemo_mesh_ds = xr.open_dataset(nemo_mesh)
       # These indices are based on eANT025; eventually should generalize based on lat, lon
       mesh_sub  = nemo_mesh_ds.isel(x=slice(450, 900), y=slice(130,350), time_counter=0)
       nemo_plt  = nemo_plot.isel(x=slice(450, 900), y=slice(130,350))
       obs_plt   = obs_plot.isel(x=slice(450, 900), y=slice(130,350))
       bias_plt  = bias.isel(x=slice(450, 900), y=slice(130,350))
       # Little helper function to help cartopy with landmasking
       def mask_land(nemo_mesh, file_var):
          lon_plot = np.ma.masked_where(mesh_sub.tmask.isel(nav_lev=0) == 0, mesh_sub.nav_lon.values)
          lat_plot = np.ma.masked_where(mesh_sub.tmask.isel(nav_lev=0) == 0, mesh_sub.nav_lat.values)
          plot_var = np.ma.masked_where(mesh_sub.tmask.isel(nav_lev=0) == 0, file_var.values)
          return lon_plot, lat_plot, plot_var 
      
       data_plot  = [nemo_plt, obs_plt, bias_plt]
       var_titles = ['Bottom temperature ('+deg_string+'C)', 'Bottom salinity ('+gkg_string+')']
       vmin = [-2, -2, -1, 34.2, 34.2, -0.4]
       vmax = [2, 2, 1, 35, 35, 0.4]

       # fig, ax = plt.subplots(2,3, figsize=(20,8), subplot_kw={'projection': ccrs.Mercator(latitude_true_scale=-70)})
       fig, ax = plt.subplots(2,3, figsize=(15,6), subplot_kw={'projection': ccrs.Mercator(latitude_true_scale=-70)}, dpi=dpi)

       for axis in ax.ravel():
          axis.set_extent([-95, -135, -76, -68], ccrs.PlateCarree())
          # axis.set_extent([-95, -160, -78, -67], ccrs.PlateCarree())
          gl = axis.gridlines(draw_labels=True);
          gl.xlines=None; gl.ylines=None; gl.top_labels=None; gl.right_labels=None;

       i=0
       for v, var in enumerate(['temp', 'salt']):
          for n, name in enumerate(['Model', 'Observations', 'Model bias']):
             lon_plt, lat_plt, var_plt = mask_land(mesh_sub, data_plot[n][var])
             img = ax[v,n].pcolormesh(lon_plt, lat_plt, var_plt, transform=ccrs.PlateCarree(), rasterized=True, cmap='RdBu_r', vmin=vmin[i], vmax=vmax[i])
             #ax[v,n].set_title(name)
             i+=1
             if n != 1:
                cax = fig.add_axes([0.04+0.44*n, 0.56-0.41*v, 0.02, 0.3])
                plt.colorbar(img, cax=cax, extend='both', label=var_titles[v])
       if return_fig:
           return fig, ax
       else:
           finished_plot(fig, fig_name=fig_name, dpi=dpi)
    else:
       # Make the plot
       fig = plt.figure(figsize=(10,7))
       gs = plt.GridSpec(2,3)
       gs.update(left=0.1, right=0.9, bottom=0.05, top=0.95, hspace=0.2, wspace=0.1)
       data_plot = [nemo_plot, obs_plot, bias]
       var_plot = ['temp', 'salt']
       var_titles = ['Bottom temperature ('+deg_string+'C)', 'Bottom salinity ('+gkg_string+')']
       alt_titles = [None, 'Observations', 'Model bias']
       vmin = [-2, -2, -0.5, 34.5, 34.5, -0.2]
       vmax = [2, 2, 0.5, 35, 35, 0.2]
       ctype = ['RdBu_r', 'RdBu_r', 'plusminus']
       i=0
       for v in range(2):
           for n in range(3):
               ax = plt.subplot(gs[v,n])
               ax.axis('equal')
               img = circumpolar_plot(data_plot[n][var_plot[v]], nemo, ax=ax, masked=True, make_cbar=False, 
                                      title=(var_titles[v] if n==0 else alt_titles[n]), 
                                      vmin=vmin[i], vmax=vmax[i], ctype=ctype[n], shade_land=False)
               i+=1
               if n != 1:
                   cax = fig.add_axes([0.01+0.46*n, 0.58-0.48*v, 0.02, 0.3])
                   plt.colorbar(img, cax=cax, extend='both' if n==0 else 'neither')
       finished_plot(fig, fig_name=fig_name, dpi=dpi)
          
# 4-panel evaluation plot of Barotropic streamfunction, winter mixed-layer depth, bottom T, bottom S as in Fig.1, Holland et al. 2014
def circumpolar_Holland_tetraptych(run_folder, nemo_domain='/gws/ssde/j25b/anthrofail/birgal/NEMO_AIS/bathymetry/domain_cfg-20260121.nc',
                                   nemo_mesh='/gws/ssde/j25b/anthrofail/birgal/NEMO_AIS/bathymetry/mesh_mask-20260121.nc',
                                   fig_name=None, dpi=None):

    from ..diagnostics import barotropic_streamfunction

    # Load NEMO gridT files for MLD and bottom T, S
    gridT_files = glob.glob(f'{run_folder}*grid_T*')
    nemo_ds     = xr.open_mfdataset(gridT_files) # load all the gridT files in the run folder
    nemo_grid   = xr.open_dataset(gridT_files[0]) # for plotting for later 
    nemo_ds = nemo_ds.rename({'e3t':'thkcello', 'x_grid_T':'x', 'y_grid_T':'y', 'e3t':'thkcello',
                              'nav_lon_grid_T':'nav_lon', 'nav_lat_grid_T':'nav_lat'})

    # Calculate the average winter (June, July, August) mixed layer depth    
    dates_month = nemo_ds.time_counter.dt.month
    nemo_winter = nemo_ds.isel(time_counter=((dates_month==6) | (dates_month==7) | (dates_month==8)))
    MLD_winter  = nemo_winter['mldr10_1'].mean(dim='time_counter')

    # Calculate the average of bottom temperature and salinity over the full time series and mask land
    nemo_plot = xr.Dataset({'temp':nemo_ds['sbt'], 'salt':nemo_ds['sbs']}).mean(dim='time_counter')
    nemo_plot = nemo_plot.assign({'MLD':MLD_winter}).rename({'x_grid_T_inner':'x', 'y_grid_T_inner':'y'})
    nemo_plot = nemo_plot.where(nemo_plot['temp']!=0)

    # Mask out anything beyond region of interest, plus ice shelf cavities for the barotropic streamfunction
    def apply_mask(data, nemo_mesh, mask_shallow=False):
       mesh_file = xr.open_dataset(nemo_mesh).isel(time_counter=0)
    
       data = data.where(mesh_file.misf!=0) # mask ice shelf
       if mask_shallow:
           # Also mask anything shallower than 500m
           data = data.where(mesh_file.bathy_metry >= 500)
       return data

    # Load velocity files for barotropic streamfunction calculation
    gridU_files = glob.glob(f'{run_folder}*grid_U*')
    gridV_files = glob.glob(f'{run_folder}*grid_V*')
    ds_u = xr.open_mfdataset(gridU_files, chunks='auto').squeeze().rename({'e3u':'thkcello'})[['uo','thkcello']]
    ds_v = xr.open_mfdataset(gridV_files, chunks='auto').squeeze().rename({'e3v':'thkcello'})[['vo','thkcello']]
    # Calculate barotropic streamfunction and average over the full time series
    ds_domcfg = xr.open_dataset(nemo_domain).isel(time_counter=0)
    strf = barotropic_streamfunction(ds_u, ds_v, ds_domcfg, periodic=True, halo=True)
    strf_masked = apply_mask(strf, nemo_mesh, mask_shallow=False)
    strf_mean   = strf_masked.mean(dim='time_counter')

    # create figure
    plot_vars = [strf_mean, nemo_plot['MLD'], nemo_plot['temp'], nemo_plot['salt']]
    titles    = ['Barotropic streamfunction (Sv)', 'Winter mixed-layer depth (m)', 'Bottom Temp. (C)', 'Bottom Sal. (g/kg)']
    vlims     = [(-50,150), (0,300), (-2,2), (34.5, 35.0)]

    fig, ax = plt.subplots(2,2, figsize=(10,10), dpi=dpi)
    args = {'masked':True, 'make_cbar':False, 'ctype':cmocean.cm.balance, 'shade_land':False}
    for i, axis in enumerate(ax.ravel()):
       img = circumpolar_plot(plot_vars[i], nemo_grid, ax=axis, title=titles[i], contour=0, vmin=vlims[i][0], vmax=vlims[i][1], **args)
       if i<2:
          cax = fig.add_axes([0.49+0.43*i, 0.55, 0.02, 0.3])
       else:
          cax = fig.add_axes([0.49+0.43*(i-2), 0.14, 0.02, 0.3])
       plt.colorbar(img, cax=cax, extend='both')

    finished_plot(fig, fig_name=fig_name, dpi=dpi)
    
    return


# Compare temperature and salinity in a depth range in NEMO (time-averaged over the given xarray Dataset) to observations: 
# Specifically, Shenji Zhou's 2024 dataset
def circumpolar_TS_vs_obs (nemo, depth_min, depth_max, nemo_mesh='/gws/ssde/j25b/anthrofail/birgal/NEMO_AIS/bathymetry/mesh_mask-20260121.nc', fig_name=None, dpi=None):

    # depth is the depth to look at (could be a slice):
    obs      = read_zhou()
    obs      = obs.where((abs(obs.depth) > depth_min) * (abs(obs.depth) <= depth_max)).mean(dim='z')
    obs_zhou = obs.drop_vars(['lat', 'lon', 'pressure', 'depth']).rename_dims({'x':'lon', 'y':'lat'})
    obs_zhou = obs_zhou.assign_coords({'lon':obs.lon.isel(y=0).values,'lat':obs.lat.isel(x=0).values}).transpose() 
    del obs
    # Regrid to the NEMO grid
    print('Interpolating Zhou 2024 dataset to grid')
    nemo_mesh = xr.open_dataset(nemo_mesh)
    obs_zhou_interp    = interp_latlon_cf_blocks(obs_zhou, nemo_mesh, method='bilinear', pster_src=False, periodic_nemo=False)
    # Now combine them, giving precedence to Shenji's dataset, then Schmidtko
    obs_plot = obs_zhou

    # Select the NEMO variables we need and time-average
    nemo_plot = xr.Dataset({'ConsTemp':nemo['thetao'], 'AbsSal':nemo['so']})
    nemo_plot = nemo_plot.where((nemo_plot.deptht > depth_min) * (nemo_plot.deptht <= depth_max)).mean(dim='deptht')
    nemo_plot = nemo_plot.where(nemo_plot['ConsTemp']!=0) # Apply NEMO land mask to both

    obs_plot
    obs_plot  = obs_plot.where(nemo_plot['ConsTemp'].notnull()*obs_plot.notnull())
    obs_plot  = obs_plot.where(nemo_plot['ConsTemp']!=0)
    nemo_plot = nemo_plot.where(nemo_plot['ConsTemp']!=0)
    # Get difference from obs
    bias = nemo_plot - obs_plot

    
    print('Creating figure')
   # Make the plot
    fig = plt.figure(figsize=(10,7))
    gs = plt.GridSpec(2,3)
    gs.update(left=0.1, right=0.9, bottom=0.05, top=0.95, hspace=0.2, wspace=0.1)
    data_plot = [nemo_plot, obs_plot, bias]
    var_plot = ['ConsTemp', 'AbsSal']
    var_titles = ['Bottom temperature ('+deg_string+'C)', 'Bottom salinity ('+gkg_string+')']
    alt_titles = [None, 'Observations', 'Model bias']
    vmin = [-2, -2, -0.5, 34.5, 34.5, -0.2]
    vmax = [2, 2, 0.5, 35, 35, 0.2]
    ctype = ['RdBu_r', 'RdBu_r', 'plusminus']
    i=0
    for v in range(2):
        for n in range(3):
            ax = plt.subplot(gs[v,n])
            ax.axis('equal')
            img = circumpolar_plot(data_plot[n][var_plot[v]], nemo, ax=ax, masked=True, make_cbar=False, 
                                   title=(var_titles[v] if n==0 else alt_titles[n]), 
                                   vmin=vmin[i], vmax=vmax[i], ctype=ctype[n], shade_land=False)
            i+=1
            if n != 1:
                cax = fig.add_axes([0.01+0.46*n, 0.58-0.48*v, 0.02, 0.3])
                plt.colorbar(img, cax=cax, extend='both' if n==0 else 'neither')
    
    finished_plot(fig, fig_name=fig_name, dpi=dpi)

# Helper function to mask the temperature and salinity from the simulation outputs for regional_profile_TS_std
# Function is very similar to extract_var_region in grid.py and could probably be replaced by it with a bit of adjustment
# Inputs
# gridT_files : list of NEMO simulation gridT files
# mask        : xarray dataset containing a mask to extract the specified region 
# Returns xarray DataArrays of temperature and salinity with NaNs everywhere except the region of
def mask_sim_region(gridT_files, mask, region_subsetx=slice(0,None), region_subsety=slice(0,None)):

    # load all the gridT files in the run folder
    nemo_ds     = xr.open_mfdataset(gridT_files)
    nemo_ds = nemo_ds.rename({'x_grid_T':'x', 'y_grid_T':'y', 'nav_lon_grid_T':'nav_lon', 'nav_lat_grid_T':'nav_lat'})
    dates_month  = nemo_ds.time_counter.dt.month
    nemo_ds      = nemo_ds.isel(time_counter=((dates_month==1) | (dates_month==2))) # select only January and February

    # Average full time series: ## average only over January and February of each year
    nemo_T = nemo_ds.thetao.isel(x=region_subsetx, y=region_subsety)
    nemo_S = nemo_ds.so.isel(x=region_subsetx, y=region_subsety)

    # region masked: fill regions outside of the mask with NaN and replace zeros with NaN for averaging
    nemo_T_masked = xr.where((mask!=0)*(nemo_T!=0), nemo_T, np.nan)
    nemo_S_masked = xr.where((mask!=0)*(nemo_S!=0), nemo_S, np.nan)

    return nemo_T_masked, nemo_S_masked

# Helper function to mask temperature and salinity from observations for regional_profile_TS_std
# Inputs
# fileT : list of temperature observation files
# fileS : list of salinity observation files
# mask  : xarray dataset containing a mask to extract the specified region 
# nemo_domcfg : string of path to NEMO domain_cfg file
# Returns xarray DataArrays of temperature and salinity with NaNs everywhere except the region of interest
def mask_obs_region(fileT, fileS, mask, nemo_domcfg='/gws/ssde/j25b/anthrofail/birgal/NEMO_AIS/bathymetry/domain_cfg-20260121.nc'):

    nemo_file = xr.open_dataset(nemo_domcfg).squeeze()

    #  set region limits based on min and max value in mask (not the exact solution but ok for now):
    mask_lon_min = (mask*nemo_file.nav_lon).min().values
    mask_lon_max = xr.where(mask*nemo_file.nav_lon !=0, mask*nemo_file.nav_lon, np.nan).max().values
    mask_lat_min = (mask*nemo_file.nav_lat).min().values
    mask_lat_max = xr.where(mask*nemo_file.nav_lat !=0, mask*nemo_file.nav_lat, np.nan).max().values

    #  load observations
    if type(fileT) == list:
        i=0
        for fT, fS in zip(fileT, fileS):
            if i==0:
                obs = read_dutrieux(eos='teos10', fileT=fT, fileS=fS)
            else:
                obs_new = read_dutrieux(eos='teos10', fileT=fT, fileS=fS)
                obs = xr.concat([obs, obs_new], 'year')
            i+=1
    else:
        obs = read_dutrieux(eos='teos10', fileT=fileT, fileS=fileS)
    array_mask   = (obs.lon >= mask_lon_min)*(obs.lon <= mask_lon_max)*(obs.lat >= mask_lat_min)*(obs.lat <= mask_lat_max)
    # mask observations:
    obs_T_masked = xr.where(array_mask, obs.ConsTemp, np.nan)
    obs_S_masked = xr.where(array_mask, obs.AbsSal, np.nan)

    return obs_T_masked, obs_S_masked
    
# Function to plot vertical profiles of regional mean annual temperature, salinity, and their standard deviations from observations and simulations
# Inputs
# run_folder             : string path to NEMO simulation run folder with grid_T files
# region                 : string of the region to calculate the profiles for (from one of the region_names in constants.py)
# option      (optional) : string specifying whether to calculate averages over continental shelf region, 'shelf', 'cavity', or 'all'
# conf        (optional) : string of name of configuration; used to subset grid to the Amundsen region when specifying eANT025 (messy)
# fig_name    (optional) : string of path to save figure to
# dir_obs     (optional) : string of path to observation directory
# nemo_domcfg (optional) : string of path to NEMO domain_cfg file 
# years_show             : which years to show, defaults to only show simulated profiles during overlap with obs, otherwise pass a list or range of the years to include
def regional_profile_TS_std(run_folder, region, option='shelf', fig_name=None, dpi=None, conf=None,
                            dir_obs='/gws/ssde/j25b/anthrofail/birgal/NEMO_AIS/observations/pierre-dutrieux/',
                            nemo_domcfg='/gws/ssde/j25b/anthrofail/birgal/NEMO_AIS/bathymetry/domain_cfg-20260121.nc',
                            years_show=np.arange(2000,2020)):
    from datetime import datetime

    # Get NEMO domain grid and mask for the specified region
    nemo_file = xr.open_dataset(nemo_domcfg).squeeze()
    mask, _, region_name = region_mask(region, nemo_file, option=option, return_name=True)
    # not the most elegant, but to speed up the calculations, subset x and y grid to the Amundsen Sea region. Specific to configuration/region:
    if conf=='eANT025':
        region_subsetx = slice(450,850); region_subsety = slice(140,300);
    else:
    	region_subsetx = slice(0,None); region_subsety = slice(0,None);  
    mask_subset = mask.isel(x=region_subsetx, y=region_subsety)

    # Find list of observations and simulation files
    # observations span 1994-2019, with mostly 2000-2019, so only take simulation files between 2000-2019 onwards
    yearly_Tobs  = glob.glob(f'{dir_obs}ASEctd_griddedMean????_PT.nc')
    yearly_Sobs  = glob.glob(f'{dir_obs}ASEctd_griddedMean????_S.nc')
    file_list    = glob.glob(f'{run_folder}*1m*grid_T*')
    yearly_TSsim = []
    for file in file_list:
        year = datetime.strptime(file.split('1m_')[1].split('_')[0], '%Y%m%d').year
        if year in years_show:
            yearly_TSsim = yearly_TSsim + [file]

    #----------- Figure ----------
    fig, ax = plt.subplots(1,4, figsize=(12,6), dpi=dpi, gridspec_kw={'width_ratios': [2, 1, 2, 1]})

    fig.suptitle(f'{region_name}', fontweight='bold')
    ax[0].set_ylabel('Depth (m)')
    titles = ['Conservative Temperature (C)', 'std', 'Absolute Salinity (g/kg)', 'std']
    for i, axis in enumerate(ax.ravel()):
        axis.set_ylim(1000, 0)
        if i!=0:
            axis.yaxis.set_ticklabels([])
        axis.set_title(titles[i])
        axis.xaxis.grid(True, which='major', linestyle='dotted')
        axis.yaxis.grid(True, which='major', linestyle='dotted')

    # Yearly profiles of model simulations:
    for file in yearly_TSsim:
        sim_T, sim_S = mask_sim_region(file, mask_subset, region_subsetx=region_subsetx, region_subsety=region_subsety)
        ax[0].plot(sim_T.mean(dim=['x','y','time_counter']), sim_T.deptht, '-k', linewidth=0.3)
        ax[2].plot(sim_S.mean(dim=['x','y','time_counter']), sim_S.deptht, '-k', linewidth=0.3)
    # mean over all the years:
    sim_T, sim_S = mask_sim_region(yearly_TSsim, mask_subset, region_subsetx=region_subsetx, region_subsety=region_subsety)
    ax[0].plot(sim_T.mean(dim=['x','y','time_counter']), sim_T.deptht, '-k', linewidth=2.5, label='Model')
    ax[2].plot(sim_S.mean(dim=['x','y','time_counter']), sim_T.deptht, '-k', linewidth=2.5)
    # standard deviation
    ax[1].plot(sim_T.mean(dim=['x','y']).std(dim='time_counter'), sim_T.deptht, '-k')
    ax[3].plot(sim_S.mean(dim=['x','y']).std(dim='time_counter'), sim_S.deptht, '-k')

    # Yearly profiles of observations:
    for obsT, obsS in zip(yearly_Tobs, yearly_Sobs):
        obs_T, obs_S = mask_obs_region(obsT, obsS, mask, nemo_domcfg=nemo_domcfg)
        ax[0].plot(obs_T.mean(dim=['lon','lat']), abs(obs_T.depth), '--c', linewidth=0.5)
        ax[2].plot(obs_S.mean(dim=['lon','lat']), abs(obs_S.depth), '--c', linewidth=0.5)
    # mean over all the years 
    obs_T, obs_S = mask_obs_region(f'{dir_obs}ASEctd_griddedMean_PT.nc', f'{dir_obs}ASEctd_griddedMean_S.nc', mask, nemo_domcfg=nemo_domcfg)
    ax[0].plot(obs_T.mean(dim=['lon','lat']), abs(obs_T.depth), '--c', linewidth=2.5, label='Observations')
    ax[2].plot(obs_S.mean(dim=['lon','lat']), abs(obs_S.depth), '--c', linewidth=2.5)
    # standard deviation
    print('Calculating standard dev. obs')
    obs_T_yearly, obs_S_yearly = mask_obs_region(yearly_Tobs, yearly_Sobs, mask, nemo_domcfg=nemo_domcfg)
    ax[1].plot(obs_T_yearly.mean(dim=['lon','lat']).std(dim='year'), abs(obs_T.depth), '-c')
    ax[3].plot(obs_S_yearly.mean(dim=['lon','lat']).std(dim='year'), abs(obs_S.depth), '-c')

    ax[0].legend(frameon=False)

    finished_plot(fig, fig_name=fig_name, dpi=dpi)

    return

# Function creates a figure with T-S diagram for simulations and for Pierre's observations in the Amundsen Sea
# Inputs:
# run_folder : string path to simulation folder
# show_obs   : (optional) boolean for whether to plot observations as well
# file_ind   : (optional) index of file to read
# time_slice : (optional) slice to subset time_counter for averaging simulation
# depth_slice: (optional) slice to subset deptht from simulation
# fig_name   : (optional) string for path to save figure if you want to save it
# return_fig : (optional) boolean for returning fig and ax
def TS_diagrams_Amundsen (run_folder, show_obs=True, file_ind=None, time_slice=None, depth_slice=None, fig_name=None, return_fig=False, smin=30, smax=35.25, tmin=-3, tmax=2.25, nbins=150):
    # --- get data ----
    
    if show_obs:
        # load observations
        obs = read_dutrieux(eos='teos10')
    
    # load nemo simulations
    gridT_files = glob.glob(f'{run_folder}*grid_T*') # load all the gridT files in the run folder
    if file_ind:
        nemo_ds = xr.open_dataset(gridT_files[file_ind]).rename({'x_grid_T':'x','y_grid_T':'y'})
    else: 
        nemo_ds = xr.open_mfdataset(gridT_files).rename({'x_grid_T':'x','y_grid_T':'y'}) 
    if time_slice:
        nemo_average = nemo_ds.isel(time_counter=time_slice).mean(dim='time_counter') 
    else:
        nemo_average = nemo_ds.mean(dim='time_counter')
    # extract specific region
    amundsen_so = extract_var_region(nemo_average, 'so'    , 'amundsen_sea')
    amundsen_to = extract_var_region(nemo_average, 'thetao', 'amundsen_sea')
    if depth_slice:
        amundsen_so = amundsen_so.isel(deptht=depth_slice)
        amundsen_to = amundsen_to.isel(deptht=depth_slice)

    # --- plot distributions -----
    if not show_obs:
        fig, ax = plt.subplots(1,1,figsize=(9,7), dpi=300)
        axis = ax
    else:
        fig, ax = plt.subplots(1,2,figsize=(18,7), dpi=300)
        axis = ax[0]
        ax[1].set_title('Amundsen Sea observations Pierre')
        plot_ts_distribution(ax[1], obs.AbsSal.values.flatten(), obs.ConsTemp.values.flatten(), plot_density=True, plot_freeze=True, smin=smin, smax=smax, tmin=tmin, tmax=tmax)

    axis.set_title('Amundsen Sea simulations')
    plot_ts_distribution(axis, amundsen_so.values.flatten(), amundsen_to.values.flatten(), plot_density=True, plot_freeze=True, bins=nbins, smin=smin, smax=smax, tmin=tmin, tmax=tmax)

    if fig_name:
        finished_plot(fig, fig_name=fig_name)
    if return_fig:
        return fig, ax
    else:
        return

# Function produces animation of transects of the Amundsen Sea shelf (with constant observation panels)
def animate_transect(run_folder, loc='shelf_west'):
    
    import tqdm

    gridT_files  = glob.glob(f'{run_folder}*grid_T*')
    nemo_ds      = xr.open_mfdataset(gridT_files)
    for t, time in enumerate(nemo_ds.time_counter):
        print(t)
        year  = time.dt.year.values
        month = time.dt.month.values
        transects_Amundsen(run_folder, transect_locations=[loc], time_slice=t, savefig=True, 
                           fig_name=f'{run_folder}animations/frames/transect_{loc}_y{year}m{month:02}.jpg')

    return

# not yet generalized for other domains
def frames_transect_Amundsen_sims(run_folder, savefig=False, transect_location='shelf_west', add_rho=False, clevels=10, 
                                  smin=33.8, smax=34.9, tmin=0.2, tmax=1.0, fig_name='',
                                  nemo_mesh='/gws/ssde/j25b/anthrofail/birgal/NEMO_AIS/bathymetry/mesh_mask-20260121.nc'):
    import warnings
    import gsw

    gridT_files  = glob.glob(f'{run_folder}*grid_T*')
    nemo_ds      = xr.open_mfdataset(gridT_files, engine='netcdf4').isel(x_grid_T=slice(580, 790), y_grid_T=slice(200,300), time_counter=slice(0,365))
    nemo_ds      = nemo_ds.rename({'x_grid_T':'x', 'y_grid_T':'y', 'nav_lon_grid_T':'nav_lon', 'nav_lat_grid_T':'nav_lat', 'deptht':'depth'}) 
    if add_rho:
        sigma        = gsw.density.sigma0(nemo_ds.so, nemo_ds.thetao)
        nemo_ds      = nemo_ds.assign({'sigma0':sigma})
        contour_var  = 'sigma0'
    else:
        contour_var  = '' 

    print(transect_amundsen[transect_location])
    print(nemo_ds.isel(time_counter=0))
    x_sim, y_sim = transect_coords_from_latlon_waypoints(nemo_ds.isel(time_counter=0), transect_amundsen[transect_location], opt_float=False)
    print(x_sim)
    sim_transect = nemo_ds.isel(x=xr.DataArray(x_sim, dims='n'), y=xr.DataArray(y_sim, dims='n'), time_counter=0)
    nemo_mesh_ds = xr.open_dataset(nemo_mesh).isel(time_counter=0,x=slice(580, 790),y=slice(200,300))
    nemomesh_tr  = nemo_mesh_ds.isel(x=xr.DataArray(x_sim, dims='n'), y=xr.DataArray(y_sim, dims='n')).rename({'nav_lev':'depth'})
    print('sim', sim_transect)
    # add tmask, iceshelfmask and depths to the simulation dataset
    sim_transect = sim_transect.assign({'gdept_0':nemomesh_tr.gdept_0, 'tmask':nemomesh_tr.tmask, 'isfdraft':nemomesh_tr.isfdraft})
    sim_distance = distance_along_transect(sim_transect)
    print('distance', sim_distance)
    
    for time in nemo_ds.time_counter:
        sim_transect = nemo_ds.isel(x=xr.DataArray(x_sim, dims='n'), y=xr.DataArray(y_sim, dims='n')).sel(time_counter=time)
        sim_transect = sim_transect.assign({'gdept_0':nemomesh_tr.gdept_0, 'tmask':nemomesh_tr.tmask, 'isfdraft':nemomesh_tr.isfdraft})

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                "The input coordinates to pcolormesh are interpreted as cell centers, but "
                "are not monotonically increasing or decreasing. This may lead to "
                "incorrectly calculated cell edges, in which case, please supply explicit "
                "cell edges to pcolormesh.",
                UserWarning,
            )

            fig, ax = plt.subplots(1,2, figsize=(14,4), dpi=125)
            kwagsT    ={'vmin':tmin,'vmax':tmax,'cmap':cmocean.cm.dense,'label':'Conservative Temp.','ylim':(1300, -10)}
            kwagsS    ={'vmin':smin,'vmax':smax,'cmap':cmocean.cm.haline,'label':'Absolute Salinity','ylim':(1300, -10)}
            kwagsrho  = {'clevels':clevels, 'contour_var':contour_var}
            kwags_mask={'mask_land':True, 'mask_iceshelf':True}
            plot_transect(ax[0], sim_distance, sim_transect, 'thetao', **kwagsT, **kwagsrho, **kwags_mask)
            plot_transect(ax[1], sim_distance, sim_transect, 'so', **kwagsS, **kwagsrho, **kwags_mask)   
            ax[0].set_xlabel('Distance (km)')
            ax[1].set_xlabel('Distance (km)')
    
            fig.suptitle(f"{time.dt.strftime('%Y-%m-%d').values}")
            #plt.close()

            if savefig:
                year=time.dt.year.values
                month=time.dt.month.values
                day=time.dt.day.values
                if fig_name:
                    finished_plot(fig, fig_name=f'{run_folder}animations/frames/transect_{transect_location}_{fig_name}_rho_y{year}m{month:02}d{day:02}.jpg')
                else:
                    finished_plot(fig, fig_name=f'{run_folder}animations/frames/transect_{transect_location}_rho_y{year}m{month:02}d{day:02}.jpg')
    return 
    
# Function produces figures of transects of observations on the Amundsen Sea shelf and simulation results    
# Inputs:
# run_folder : string path to folder containing NEMO simulations (gridT files)
# savefig    : (optional) boolean whether to save figure within figures sub-directory in run_folder
def transects_Amundsen(run_folder, transect_locations=['Getz_left','Getz_right','Dotson','PI_trough','shelf_west','shelf_mid','shelf_east','shelf_edge'], 
                       time_slice=("2000-01-01", "2015-12-31"), tmin=-2, tmax=0.5, smin=33, smax=35, savefig=False, ylim=(1300, -20), 
                       nemo_mesh='/gws/ssde/j25b/anthrofail/birgal/NEMO_AIS/bathymetry/mesh_mask-20260121.nc', fig_dir='', fig_name=''):
    
    # load nemo simulations
    gridT_files  = glob.glob(f'{run_folder}*grid_T*')
    nemo_ds      = xr.open_mfdataset(gridT_files).sel(time_counter=time_slice) # load all the gridT files in the run folder
    nemo_ds      = nemo_ds.rename({'x_grid_T':'x', 'y_grid_T':'y', 'nav_lon_grid_T':'nav_lon', 'nav_lat_grid_T':'nav_lat', 'deptht':'depth'})
    nemo_results = nemo_ds.mean(dim='time_counter')
    nemo_mesh_ds = xr.open_dataset(nemo_mesh).squeeze()
    
    # load observations:
    obs          = read_dutrieux(eos='teos10')
    dutrieux_obs = obs.assign({'nav_lon':obs.lon, 'nav_lat':obs.lat}).rename_dims({'lat':'y', 'lon':'x'})
    
    # calculate transects and plot:
    for transect in transect_locations:
        # get coordinates for the transect:
        x_obs, y_obs = transect_coords_from_latlon_waypoints(dutrieux_obs, transect_amundsen[transect], opt_float=False)
        x_sim, y_sim = transect_coords_from_latlon_waypoints(nemo_mesh_ds, transect_amundsen[transect], opt_float=False)

        # subset the datasets and nemo_mesh to the coordinates of the transect:
        obs_transect = dutrieux_obs.isel(x=xr.DataArray(x_obs, dims='n'), y=xr.DataArray(y_obs, dims='n'))
        sim_transect = nemo_results.isel(x=xr.DataArray(x_sim, dims='n'), y=xr.DataArray(y_sim, dims='n'))
        nemo_mesh_transect  = nemo_mesh_ds.isel(x=xr.DataArray(x_sim, dims='n'), y=xr.DataArray(y_sim, dims='n')).rename({'nav_lev':'depth'})

        # add tmask, iceshelfmask and depths to the simulation dataset
        sim_transect = sim_transect.assign({'gdept_0':nemo_mesh_transect.gdept_0, 'tmask':nemo_mesh_transect.tmask, 'isfdraft':nemo_mesh_transect.isfdraft})

        # calculate the distance of each point along the transect relative to the start of the transect:
        obs_distance = distance_along_transect(obs_transect)
        sim_distance = distance_along_transect(nemo_mesh_transect)

        # visualize the transect:
        fig, ax = plt.subplots(2,2, figsize=(15,6), dpi=300)
        kwagsT    ={'vmin':tmin,'vmax':tmax,'cmap':cmocean.cm.dense,'label':'Conservative Temp.', 'ylim':ylim}
        kwagsS    ={'vmin':smin,'vmax':smax,'cmap':cmocean.cm.haline,'label':'Absolute Salinity', 'ylim':ylim}
        kwags_mask={'mask_land':True, 'mask_iceshelf':True}
        ax[0,0].set_title('Observations Dutrieux')
        ax[0,1].set_title('Observations Dutrieux')
        ax[1,0].set_title('Model simulations')
        ax[1,1].set_title('Model simulations')
        plot_transect(ax[0,0], obs_distance, obs_transect, 'ConsTemp', **kwagsT)
        plot_transect(ax[1,0], sim_distance, sim_transect, 'thetao', **kwagsT, **kwags_mask) 
        plot_transect(ax[0,1], obs_distance, obs_transect, 'AbsSal', **kwagsS)
        plot_transect(ax[1,1], sim_distance, sim_transect, 'so', **kwagsS, **kwags_mask) 
        ax[1,0].set_xlabel('Distance (km)')
        ax[1,1].set_xlabel('Distance (km)')

        if savefig:
            if fig_name:
                finished_plot(fig, fig_name=f'{fig_dir}evaluation_transect_{transect}_{fig_name}.jpg')
            else:
                finished_plot(fig, fig_name=f'{fig_dir}evaluation_transect_{transect}.jpg')

    return

# Set up list of timeseries for evaluation deck
def timeseries_types_extended ():

    regions = ['all', 'larsen', 'filchner_ronne', 'east_antarctica', 'amery', 'ross', 'west_antarctica', 'dotson_cosgrove', 'amundsen_sea','bellingshausen_sea', 'getz']
    var_names = ['massloss', 'shelf_bwtemp', 'shelf_bwsalt', 'cavity_bwtemp', 'cavity_bwsalt', 'cavity_thermocline','shelf_thermocline']
    var_names_ASE = ['massloss', 'shelf_temp_btw_200_700m', 'shelf_salt_btw_200_700m', 'cavity_bwtemp', 'cavity_bwsalt', 'cavity_thermocline','shelf_thermocline']
    timeseries_types_T = []
    for region in regions:
        if region == 'dotson_cosgrove':
            var_names_use = var_names_ASE
        else:
            var_names_use = var_names
        for var in var_names_use:
            timeseries_types_T.append(region+'_'+var)
    timeseries_types_U = ['drake_passage_transport', 'weddell_gyre_transport', 'ross_gyre_transport']
    timeseries_types = {'T' : timeseries_types_T,
                        'U' : timeseries_types_U}
    return timeseries_types


# Precompute timeseries for extended analysis from Birgit's NEMO config
# eg for latest 'best' ERA5 case, uncompressed: in_dir='/gws/ssde/j25b/terrafirma/kaight/NEMO_AIS/birgit_baseline/"
def update_timeseries_extended_NEMO_AIS (in_dir, suite_id='AntArc', out_dir='./', transport=True):

    print(in_dir)
    domain_cfg = '/gws/ssde/j25b/anthrofail/birgal/NEMO_AIS/bathymetry/domain_cfg-20260108.nc'
    timeseries_types = timeseries_types_extended()

    if transport:
        gtypes = timeseries_types
    else:
        gtypes = timeseries_types[:-1]

    for gtype in gtypes:
        update_simulation_timeseries(suite_id, timeseries_types[gtype], timeseries_file=f'timeseries_{gtype}.nc', timeseries_dir=out_dir, config='eANT025', sim_dir=in_dir, halo=False, gtype=gtype, domain_cfg=domain_cfg)


# Set up list of timeseries for evaluation deck
def timeseries_types_evaluation (massloss=True, gyres=True):

    regions = ['all', 'larsen', 'filchner_ronne', 'east_antarctica', 'amery', 'ross', 'west_antarctica', 'dotson_cosgrove']    
    var_names = ['massloss', 'shelf_bwtemp', 'shelf_bwsalt']
    var_names_ASE = ['massloss'] #, 'shelf_temp_btw_200_700m', 'shelf_salt_btw_200_700m']
    timeseries_types_T = []
    for region in regions:
        if region == 'dotson_cosgrove':
            var_names_use = var_names_ASE
        else:
            var_names_use = var_names
        for var in var_names_use:
            if not massloss and var == 'massloss':
                continue
            timeseries_types_T.append(region+'_'+var)
    timeseries_types_U = ['drake_passage_transport']
    if gyres:
        timeseries_types_U += ['weddell_gyre_transport', 'ross_gyre_transport']
    timeseries_types = {'T' : timeseries_types_T,
                        'U' : timeseries_types_U,
                        'icemod' : ['hice_max']}
    return timeseries_types


# Precompute timeseries for evaluation deck from Birgit's NEMO config
# eg for latest 'best' ERA5 case, uncompressed: in_dir='/gws/ssde/j25b/terrafirma/kaight/NEMO_AIS/birgit_baseline/"
def update_timeseries_evaluation_NEMO_AIS (in_dir, suite_id='AntArc', out_dir='./', transport=True):

    domain_cfg = '/gws/ssde/j25b/anthrofail/birgal/NEMO_AIS/bathymetry/domain_cfg-20260121.nc'
    timeseries_types = timeseries_types_evaluation()

    if transport:
        gtypes = timeseries_types
    else:
        gtypes = timeseries_types[:-1]

    for gtype in gtypes:
        update_simulation_timeseries(suite_id, timeseries_types[gtype], timeseries_file='timeseries_'+gtype+'.nc', timeseries_dir=out_dir, config='eANT025', sim_dir=in_dir, halo=False, gtype=gtype, domain_cfg=domain_cfg)


# As above, for UKESM suites (pass version=1 or 2)
def update_timeseries_evaluation_UKESM (suite_id, base_dir='./', in_dir=None, out_dir=None, timeseries_types=None, transport=True, version=1, halo=None):

    if version == 1:
        if halo is None:
            halo = True
        convert_teos10 = True
    elif version == 2:
        if halo is None:
            halo = False
        convert_teos10 = False            
    else:
        raise Exception('Unknown UKESM version '+str(version))
        
    if timeseries_types is None:
        timeseries_types = timeseries_types_evaluation()
    if in_dir is None:
        in_dir = base_dir+'/'+suite_id+'/'
    if out_dir is None:
        out_dir = in_dir        

    gtypes = ['T']
    if transport:
        gtypes += ['U']
    for gtype in gtypes:
        if gtype not in timeseries_types:
            continue
        if halo:
            domain_cfg = '/gws/ssde/j25b/terrafirma/kaight/input_data/grids/domcfg_eORCA1v2.2x.nc'
            if not os.path.isfile(domain_cfg):
                # MO
                domain_cfg = 'domcfg_eORCA1v2.2x.nc'
        else:
            domain_cfg = '/gws/ssde/j25b/terrafirma/kaight/UKESM2/domain_cfg-bathy_meter_eORCA1_Storkey_spliceBedMachine3_nohalo_OLDLSM2-min0.nc'
            if not os.path.isfile(domain_cfg):
                domain_cfg = 'domain_cfg-bathy_meter_eORCA1_Storkey_spliceBedMachine3_nohalo_OLDLSM2-min0.nc'
        update_simulation_timeseries(suite_id, timeseries_types[gtype], timeseries_file='timeseries_'+gtype+'.nc', timeseries_dir=out_dir, sim_dir=in_dir, halo=halo, gtype=gtype, domain_cfg=domain_cfg, convert_teos10=convert_teos10)


# Different set of timeseries for Southern Ocean tuning project (Orca Team)
def update_timeseries_orca (suite_id, base_dir='./', in_dir=None, out_dir=None, version=2, halo=None):

    timeseries_types = {'T': ['SO_temp', 'all_shelf_bwtemp', 'all_shelf_bwsalt'],
                        'U': ['drake_passage_transport']}

    update_timeseries_evaluation_UKESM(suite_id, base_dir=base_dir, in_dir=in_dir, out_dir=out_dir, timeseries_types=timeseries_types, version=version, halo=halo)
        

# Bug with Dotson-Cosgrove mask definition means we need to redo those timeseries variables only
def redo_dotson_cosgrove_timeseries (in_dir, out_dir='./'):

    var_names_ASE = ['massloss', 'shelf_temp_btw_200_700m', 'shelf_salt_btw_200_700m']
    timeseries_types = ['dotson_cosgrove_'+var for var in var_names_ASE]
    timeseries_file_old = 'timeseries_T.nc'
    timeseries_file_new = 'timeseries_redo.nc'
    update_simulation_timeseries('L121', timeseries_types, timeseries_file=timeseries_file_new, timeseries_dir=out_dir, config='eANT025', sim_dir=in_dir, halo=False, gtype='T')
    # Merge with old file
    print('Merging')
    ds_old = xr.open_dataset(out_dir+'/'+timeseries_file_old)
    ds_new = xr.open_dataset(out_dir+'/'+timeseries_file_new)
    for var in ds_new:
        ds_old[var] = ds_new[var]
    overwrite_file(ds_old, out_dir+'/'+timeseries_file_old)


# Precompute some Hovmollers
def update_hovmollers_evaluation_NEMO_AIS (in_dir, suite_id='AntArc', out_dir='./'):

    hovmoller_types = ['dotson_cosgrove_shelf_'+var for var in ['temp', 'salt']]
    update_simulation_timeseries(suite_id, hovmoller_types, timeseries_file='hovmollers.nc', timeseries_dir=out_dir, config='eANT025', sim_dir=in_dir, halo=False, gtype='T', hovmoller=True)


def update_hovmollers_evaluation_UKESM (suite_id, base_dir='./', in_dir=None, out_dir=None, version=1, regions=['dotson_cosgrove'], halo=None):

    hovmoller_types = []
    for region in regions:
        hovmoller_types += [region+'_shelf_'+var for var in ['temp', 'salt']]
    if in_dir is None:
        in_dir = base_dir+'/'+suite_id+'/'
    if out_dir is None:
        out_dir = in_dir
    if version == 1:
        if halo is None:
            halo = True
        convert_teos10 = True
    elif version == 2:
        if halo is None:
            halo = False
        convert_teos10 = False
    else:
        raise Exception('Unknown UKESM version '+str(version))

    update_simulation_timeseries(suite_id, hovmoller_types, timeseries_file='hovmollers.nc', timeseries_dir=out_dir, sim_dir=in_dir, halo=halo, gtype='T', hovmoller=True, convert_teos10=convert_teos10)


def plot_evaluation_timeseries_shelf (timeseries_file='timeseries_T.nc', hovmoller_file='hovmollers.nc', obs_file_casts='/gws/ssde/j25b/terrafirma/kaight/input_data/OI_climatology_casts.nc', fig_name=None):

    for fname in [timeseries_file, hovmoller_file]:
        if not os.path.isfile(fname):
            print('Warning: '+fname+' does not exist. Skipping plot.')
            return

    regions = ['all', 'larsen', 'filchner_ronne', 'east_antarctica', 'amery', 'ross', 'west_antarctica', 'dotson_cosgrove']    
    var_names = ['massloss', 'shelf_bwtemp', 'shelf_bwsalt']
    var_names_ASE = ['massloss', 'shelf_temp', 'shelf_salt']
    var_names_obs = [None, 'ct', 'sa']
    units = ['Gt/y', deg_string+'C', gkg_string]
    var_titles = ['Basal mass loss\n('+units[0]+')', 'Temperature ('+units[1]+')\n on continental shelf', 'Salinity on\n continental shelf']
    num_regions = len(regions)
    num_var = len(var_names)
    smooth = 2*months_per_year

    # Open files
    ds = xr.open_dataset(timeseries_file, decode_times=time_coder)
    ds_hov = xr.open_dataset(hovmoller_file, decode_times=time_coder)
    ds_obs = xr.open_dataset(obs_file_casts, decode_times=time_coder)
    # Calculate annual means of Hovmollers
    ds_hov_annual = ds_hov.groupby('time_centered.year').mean('time_centered')
    # Also full time-mean
    ds_hov_tavg = ds_hov.mean('time_centered')    

    # Make plot
    fig = plt.figure(figsize=(14,7))
    rows = num_regions//2
    columns = num_var*4*2 + 2
    gs = plt.GridSpec(rows, columns)
    gs.update(left=0.01, right=0.99, bottom=0.08, top=0.92, hspace=0.2, wspace=3)
    for n in range(num_regions):
        for v in range(num_var):
            y0 = 1 + (4*num_var+1)*(n//rows) + v*4
            ax = plt.subplot(gs[n%rows, y0:y0+4])
            var = regions[n]+'_'
            if regions[n] == 'dotson_cosgrove':
                var += var_names_ASE[v]
                hovmoller = v > 0
            else:
                var += var_names[v]
                hovmoller = False
            if not hovmoller:
                # Simple timeseries
                # Plot data; monthly in thin grey, 2-year running mean in thicker black
                time = ds['time_centered']
                try:
                    ax.plot(time, ds[var], color='DarkGrey', linewidth=0.5)
                except(TypeError):
                    # The above fails with 360-day years
                    ax.plot_date(time, ds[var], '-', color='DarkGrey', linewidth=0.5)
                data_smoothed = moving_average(ds[var], smooth)
                try:
                    ax.plot(data_smoothed.time_centered, data_smoothed,  color='black', linewidth=1.5)
                except(TypeError):
                    ax.plot_date(data_smoothed.time_centered, data_smoothed, '-', color='black', linewidth=1.5)
                # Plot obs; central estimate in dashed blue, uncertainty range in shaded blue
                if 'massloss' in var:
                    obs_mean = adusumilli_melt[regions[n]]
                    obs_std = adusumilli_std[regions[n]]                
                else:
                    if 'temp' in var:
                        m = 0
                    elif 'salt' in var:
                        m = 1
                    obs_mean = zhou_TS[regions[n]][m]
                    obs_std = zhou_TS_std[regions[n]][m]
                ax.axhline(obs_mean, color='blue', linestyle='dashed', linewidth=1)
                ax.axhspan(obs_mean-obs_std, obs_mean+obs_std, color='DodgerBlue', alpha=0.1)
                ax.set_xlim([time[0], time[-1]])
                if n%rows == rows-1:
                    ax.tick_params(axis='x', labelrotation=90)
                else:
                    ax.set_xticklabels([])
            else:
                # Plot annually-averaged casts in thin grey, and full time-average in thicker black
                depth = ds_hov_annual['deptht']
                depth_masked = depth.where(ds_hov_tavg[var].notnull())
                for t in range(ds_hov_annual.sizes['year']):
                    ax.plot(ds_hov_annual[var].isel(year=t), depth, color='DarkGrey', linewidth=0.5)
                ax.plot(ds_hov_tavg[var], depth, color='black', linewidth=1.5)
                # Plot obs
                obs_mean = ds_obs[var_names_obs[v]+'_cast_'+regions[n]]
                obs_err = ds_obs[var_names_obs[v]+'_mse_cast_'+regions[n]]
                obs_min = obs_mean-obs_err
                obs_max = obs_mean+obs_err
                obs_depth = ds_obs['pressure']
                ax.fill_betweenx(obs_depth, obs_min, obs_max, color='DodgerBlue', alpha=0.1)
                ax.plot(obs_mean, obs_depth, color='blue', linestyle='dashed', linewidth=1)
                ax.set_ylim([depth_masked.max(), depth_masked.min()])
                if v == 2:
                    ax.set_yticklabels([])
                    ax.set_ylabel('depth (m)')
                ax.set_xlabel(units[v])
            ax.grid(linestyle='dotted')
            ax.tick_params(axis='both', labelsize=7)
            if n%(rows) == 0:
                # Variable title and units on top
                ax.set_title(var_titles[v], fontsize=11)
            if v == 0:
                # Label region on the left
                plt.text(-0.3, 0.5, region_names[regions[n]], fontsize=10, ha='center', va='center', transform=ax.transAxes, rotation=90)
            else:
                # Label depth
                if n == 0:
                    depth_label = '(bottom)'
                    xpos = 0.05
                elif hovmoller:
                    depth_label = '(cast)'
                    xpos = 0.7
                else:
                    depth_label = ''
                    xpos = 0
                plt.text(xpos, 0.95, depth_label, fontsize=8, ha='left', va='top', transform=ax.transAxes)
    finished_plot(fig, fig_name=fig_name)


def plot_evaluation_timeseries_transport (timeseries_file='timeseries_U.nc', fig_name=None):

    if not os.path.isfile(timeseries_file):
        print('Warning: '+timeseries_file+' does not exist. Skipping plot.')
        return

    var_names = ['drake_passage_transport', 'weddell_gyre_transport', 'ross_gyre_transport']
    var_titles = ['Drake Passage', 'Weddell Gyre', 'Ross Gyre']
    num_var = len(var_names)
    smooth = 2*months_per_year

    ds = xr.open_dataset(timeseries_file, decode_times=time_coder)

    fig = plt.figure(figsize=(10,3))
    gs = plt.GridSpec(1, num_var)
    gs.update(left=0.06, right=0.99, bottom=0.2, top=0.9, wspace=0.15)
    for v in range(num_var):
        ax = plt.subplot(gs[0,v])
        time = ds['time_centered']
        try:
            ax.plot(time, ds[var_names[v]], color='DarkGrey', linewidth=1)
        except(TypeError):
            ax.plot_date(time, ds[var_names[v]], '-', color='DarkGrey', linewidth=1)
        data_smoothed = moving_average(ds[var_names[v]], smooth)
        try:
            ax.plot(data_smoothed.time_centered, data_smoothed, color='black', linewidth=1.5)
        except(TypeError):
            ax.plot_date(data_smoothed.time_centered, data_smoothed, '-', color='black', linewidth=1.5)
        region = var_names[v][:var_names[v].index('_transport')]
        obs_mean = transport_obs[region]
        obs_std = transport_std[region]
        ax.axhline(obs_mean, color='blue', linestyle='dashed', linewidth=1)
        ax.axhspan(obs_mean-obs_std, obs_mean+obs_std, color='DodgerBlue', alpha=0.1)
        ax.set_xlim([time[0], time[-1]])
        ax.set_title(var_titles[v])
        if v == 0:
            ax.set_ylabel('Transport (Sv)')
        ax.grid(linestyle='dotted')
        ax.tick_params(axis='x', labelrotation=90)
    finished_plot(fig, fig_name=fig_name, dpi=300)
        

# Calculate the observed mean and uncertainty of T and S on the shelf averaged over each region, from the Zhou 2025 climatology. Print the results. Also save vertical casts for some regions (in a 1D NetCDF file), and the map of bottom T and S (in a 2D NetCDF file).
def preproc_shenjie (obs_file='/gws/ssde/j25b/terrafirma/kaight/input_data/OI_climatology.nc', bathy_file='/gws/ssde/j25b/terrafirma/kaight/input_data/shenjie_climatology_bottom_TS.nc', out_file='OI_climatology_2D.nc', out_file_casts='OI_climatology_casts.nc'):

    regions_bottom = ['all', 'larsen', 'filchner_ronne', 'east_antarctica', 'amery', 'ross', 'west_antarctica']
    regions_casts = ['dotson_cosgrove']
    bottom_thickness = 150
    var_names = ['ct', 'ct_mse', 'sa', 'sa_mse']

    ds = xr.open_dataset(obs_file).squeeze().transpose('nz', 'ny', 'nx')

    # Read bathymetry from alternate file
    ds_bathy = xr.open_dataset(bathy_file).rename_dims({'NB_x':'nx', 'NB_y':'ny'}).drop_vars(['shelf_mask']).transpose()
    # Swap sign on bathymetry and mask land
    ds_bathy['bathymetry'] = -1*ds_bathy['bathymetry']    
    # Build shelf mask
    ds_bathy = build_shelf_mask(ds_bathy)[1]
    # Now mask land (and cavities) - crucially after shelf mask constructed otherwise the Brunt overhang disconnects it
    ds_bathy['shelf_mask'] = xr.where(ds[var_names[0]].isel(nz=0).notnull(), ds_bathy['shelf_mask'], 0)
    # Copy the two variables we need over to the main dataset
    ds = ds.assign({'bathymetry':ds_bathy['bathymetry'], 'shelf_mask':ds_bathy['shelf_mask']})
    ds_bathy.close()
    
    # Precompute the region masks
    for region in regions_bottom+regions_casts:
        if region == 'east_antarctica':
            # Do this one at the end
            continue
        mask, ds = region_mask(region, ds, option='shelf')
    # Now do East Antarctica: what's left when you remove the others
    mask = ds['all_shelf_mask'].copy()
    for region in regions_bottom[1:]:
        if region not in ['east_antarctica', 'amery']:
            mask -= ds[region+'_shelf_mask']*mask
    # Now slice out disconnected regions by imposing bounds
    region = 'east_antarctica'
    mask = xr.where((region_edges[region][0][0] < ds['longitude'])*(ds['longitude'] < region_edges[region][1][0]), mask, 0).transpose()
    ds = ds.assign({'east_antarctica_shelf_mask':mask})

    # Get area integrands
    lon = ds['longitude'].data
    lon_mid = 0.5*(lon[:-1] + lon[1:])
    lon_edges = np.concatenate(([0.5*(lon_mid[0] + lon_mid[-1] - 360)], lon_mid, [0.5*(lon_mid[0] + 360 + lon_mid[-1])]))
    lat = ds['latitude'].data
    lat_mid = 0.5*(lat[:-1] + lat[1:])
    lat_edges = np.concatenate(([2*lat_mid[0] - lat_mid[1]], lat_mid, [2*lat_mid[-1] - lat_mid[-2]]))
    lon_edges, lat_edges = np.meshgrid(lon_edges, lat_edges)
    lon, lat = np.meshgrid(lon, lat)
    dlon = lon_edges[1:,1:] - lon_edges[1:,:-1]
    dlat = lat_edges[1:,1:] - lat_edges[:-1,1:]
    dx = rEarth*np.cos(lat*deg2rad)*dlon*deg2rad
    dy = rEarth*dlat*deg2rad
    dA = xr.DataArray(dx*dy, coords={'ny':ds['ny'], 'nx':ds['nx']})
    # Get depth integrand
    z = ds['pressure']
    z_mid = 0.5*(z[:-1] + z[1:])
    z_edges = np.concatenate(([2*z_mid[0] - z_mid[1]], z_mid, [2*z_mid[-1] - z_mid[-2]]))
    dz = z_edges[1:] - z_edges[:-1]
    dz = xr.DataArray(dz, coords={'nz':ds['nz']})

    # 3D land mask
    land_mask_3d = xr.where(ds[var_names[0]].notnull(), 1, 0)
    # Mask for bottom layer: within 150 m of bathymetry (assume pressure in dbar = depth in m)
    bathy = ds['bathymetry']
    bottom_mask = xr.where((z<bathy)*(z>bathy-bottom_thickness)*land_mask_3d, 1, 0)

    # Loop over variables we care about
    ds_out = None
    ds_casts = None
    for var in var_names:
        print('\n'+var)
        data = ds[var]
        data.load()
        if 'mse' in var:
            # Extra mask on uncertainty variables
            data = data.where(data!=1e10)
            bottom_mask_tmp = bottom_mask.where(data!=1e10)
        else:
            bottom_mask_tmp = bottom_mask
        # First calculate bottom values area-averaged over given regions
        # Vertically average over depth range
        var_2D = (data*dz*bottom_mask_tmp).sum(dim='nz')/(dz*bottom_mask_tmp).sum(dim='nz')
        if ds_out is None:
            ds_out = xr.Dataset({var+'_bottom':var_2D})
            for varg in ['latitude', 'longitude']:
                ds_out = ds_out.assign({varg:ds[varg].squeeze()})
        else:
            ds_out = ds_out.assign({var+'_bottom':var_2D})
        for region in regions_bottom:
            mask = ds[region+'_shelf_mask']
            area = (dA*mask).where(var_2D.notnull())
            var_avg = (var_2D*area).sum()/area.sum()
            print(region+' (bottom): '+str(var_avg.item()))
        # Now casts
        for region in regions_casts:
            mask = ds[region+'_shelf_mask']
            mask_3d = xr.broadcast(mask, land_mask_3d)[0]*land_mask_3d
            dA_3d = xr.broadcast(dA, mask_3d)[0]
            area_3d = (dA_3d*mask_3d).where(data.notnull())
            var_cast = (data*area_3d).sum(dim=['nx','ny'])/area_3d.sum(dim=['nx','ny'])
            if ds_casts is None:
                ds_casts = xr.Dataset({var+'_cast_'+region:var_cast, 'pressure':ds['pressure'].squeeze()})
            else:
                ds_casts = ds_casts.assign({var+'_cast_'+region:var_cast})
    ds_out.to_netcdf(out_file)
    ds_casts.to_netcdf(out_file_casts)


# Precompute variables averaged over the last part of the simulation (default 20 years). Convert to TEOS-10 if it's not already.
# config can be NEMO_AIS, UKESM1, UKESM2
# option: 'bottom_TS' (bottom T and S), 'zonal_TS' (zonal mean T and S), 'seaice' (sea ice area and thickness in Feb and Sept), 'ismr' (ice shelf basal melt rate converted to m/y), 'vel' (barotropic u and v on the tracer grid)
# Can set year_range=[start_year, end_year] showing the range of years to process, otherwise will choose the num_years last years (default last 20 years)
def precompute_avg (option='bottom_TS', config='NEMO_AIS', suite_id=None, in_dir=None, year_range=None, num_years=20, out_file=None):

    if out_file is None:
        if year_range is not None:
            out_file = option+'_'+str(year_range[0])+'-'+str(year_range[1])+'_avg.nc'
        else:
            out_file = option+'_avg.nc'
        
    if option == 'bottom_TS':
        if config == 'NEMO_AIS':
            var_names = ['sbt', 'sbs']
        elif config == 'UKESM1':
            var_names = ['tob', 'sob']
        elif config == 'UKESM2':
            var_names = ['thetaob_con', 'sob_abs']
    elif option == 'zonal_TS':
        if config == 'UKESM2':
            var_names = ['thetao_con', 'so_abs']
        else:
            var_names = ['thetao', 'so']
    elif option == 'seaice':
        months = [2, 9]
        time_flags = ['_min', '_max']
        if config in ['NEMO_AIS', 'UKESM2']:
            var_names = ['siconc', 'sivolu']
        elif config == 'UKESM1':
            raise Exception('Not coded precompute_avg for CICE variables yet')
    elif option == 'ismr':
        # Convert from kg/m2/s of freshwater to m/y of ice
        factor = rho_ice/(rho_fw**2)*sec_per_year
        if config == 'NEMO_AIS':
            var_names = ['fwfisf']
        elif config in ['UKESM1', 'UKESM2']:
            var_names = ['sowflisf']
            if config == 'UKESM1':
                factor *= -1
    elif option == 'vel':
        var_names = ['uo', 'vo']
        
    if config == 'NEMO_AIS':
        if suite_id is None:
            suite_id = 'AntArc'
        if in_dir is None:
            in_dir = './'
        file_head = 'eANT025.'+suite_id+'_1m_'
        if option == 'seaice':
            file_tail = '_icemod.nc'
        elif option == 'ismr':
            file_tail = '_SBC.nc'
        else:
            file_tail = '_grid_T.nc'
        eos = 'teos10'
    elif config in ['UKESM1', 'UKESM2']:
        if suite_id is None:
            raise Exception('Must set suite_id')
        if in_dir is None:
            in_dir = suite_id + '/'
        file_head = 'nemo_'+suite_id+'o_1m_'
        file_tail = 'grid-T.nc'
        if config == 'UKESM1':
            if option == 'ismr':
                file_tail = 'isf-T.nc'                
            eos = 'eos80'
        elif config == 'UKESM2':
            eos = 'teos10'            

    # Find all the output filenames        
    nemo_files = find_files_in_range(in_dir, file_head, file_tail, year_range=year_range)
    # Find the number of months per file
    ds = xr.open_dataset(nemo_files[0], decode_times=time_coder)
    months_per_file = ds.sizes['time_counter']
    if months_per_file not in [1, months_per_year]:
        raise Exception('Invalid months_per_file = '+str(months_per_file))
    ds.close()
    if year_range is not None:
        num_t = len(nemo_files)
    else:
        # Select the last num_years
        num_t = int(num_years*months_per_year/months_per_file)
        if num_t > len(nemo_files):
            # Not enough years
            # Figure out the number of complete years
            num_years = int(len(nemo_files)*months_per_file/months_per_year)
            if num_years == 0:
                raise Exception('Less than 1 year of simulation completed. Cannot calculate averages')
            print('Warning: reducing num_years to '+str(num_years)+' as simulation is too short.')
            num_t = int(num_years*months_per_year/months_per_file)
        nemo_files =  nemo_files[-num_t:]

    # Now read one file at a time
    if option == 'seaice':
        ds_accum = [None, None]
    else:
        ds_accum = None
    depth_3d = None
    for file_path in nemo_files:
        print('Processing '+file_path)
        ds = xr.open_dataset(file_path, decode_times=time_coder)
        if option == 'vel':
            # Inner function to process one component of velocity
            # Inner function to open the corresponding u or v file, depth-average velocity, and interpolate to the tracer grid
            def process_vel (ds, gtype, var):
                # Open the u or v file corresponding to this tracer file
                ds_vel = xr.open_dataset(file_path.replace('T.nc', gtype+'.nc'))
                z_name = 'depth'+gtype.lower()
                dz_name_vel = dz_name(ds_vel, gtype=gtype)
                lon_name_vel, lat_name_vel = latlon_name(ds_vel)
                ds_vel = ds_vel.drop_vars({lon_name_vel, lat_name_vel})
                # Loop over time indices to save memory
                vel_interp = None
                mask_3d = None
                for t in range(ds_vel.sizes['time_counter']):
                    ds_tmp = ds_vel.isel(time_counter=slice(t,t+1))
                    ds_tmp = ds_tmp[[var, dz_name_vel]]
                    ds_tmp.load()
                    if mask_3d is None:
                        # Land mask: where identically zero
                        mask_3d = xr.where(ds_tmp[var]==0, 0, 1)
                    # Vertically average
                    dz = ds_tmp[dz_name_vel]*mask_3d
                    vel_avg = (ds_tmp[var]*dz).sum(dim=z_name)/dz.sum(dim=z_name)
                    # Interpolate to tracer grid
                    vel_tmp = interp_grid(vel_avg, gtype, 'T', halo=False)
                    if vel_interp is None:
                        vel_interp = vel_tmp
                    else:
                        vel_interp = xr.concat([vel_interp, vel_tmp], dim='time_counter')
                # Put back into the T-grid dataset - careful with coordinates, and allow for the case where the old and new coordinates have the same names (x, y) but different values 
                x_name_old, y_name_old = xy_name(ds_vel)
                x_name_new, y_name_new = xy_name(ds)
                vel_interp = vel_interp.assign_coords({x_name_old:ds[x_name_new].values, y_name_old:ds[y_name_new].values})
                if x_name_old != x_name_new:
                    vel_interp = vel_interp.rename({x_name_old:x_name_new, y_name_old:y_name_new})
                ds = ds.assign({var:vel_interp})
                return ds
            ds = process_vel(ds, 'U', var_names[0])
            ds = process_vel(ds, 'V', var_names[1])                
        if config in ['UKESM1', 'UKESM2'] and ds['nav_lat'].max() > 0:
            # Need to drop everything except the Southern Ocean
            ds = ds.isel(y=slice(0,114))
        if eos == 'eos80' and option in ['bottom_TS', 'zonal_TS'] and depth_3d is None:
            depth_3d = xr.broadcast(ds['deptht'], ds['so'])[0].where(ds['so']!=0)
            depth_bottom =  depth_3d.max(dim='deptht')               
        # Select only variables we want, and mask where identically zero
        lon_name, lat_name = latlon_name(ds)
        ds_var = ds[var_names].where(ds[var_names[0]]!=0)
        # Add in some grid variables
        if 'bounds_'+lon_name in ds:
            bounds_lon = 'bounds_'+lon_name
            bounds_lat = 'bounds_'+lat_name
        else:
            bounds_lon = 'bounds_lon'
            bounds_lat = 'bounds_lat'
        ds = ds_var.merge(ds[[lon_name, lat_name, bounds_lon, bounds_lat]])
        if eos == 'eos80' and option in ['bottom_TS', 'zonal_TS']:
            # Convert to TEOS-10
            pot_temp = ds[var_names[0]]
            prac_salt = ds[var_names[1]]
            if option == 'bottom_TS':
                depth = depth_bottom
            elif option == 'zonal_TS':
                depth = depth_3d
            abs_salt = gsw.SA_from_SP(prac_salt, depth, ds[lon_name], ds[lat_name])
            con_temp = gsw.CT_from_pt(abs_salt, pot_temp)
            ds[var_names[0]] = con_temp.assign_attrs(long_name='conservative temperature, TEOS-10')
            ds[var_names[1]] = abs_salt.assign_attrs(long_name='absolute salinity, TEOS-10')            
        if months_per_file == months_per_year:
            if option == 'seaice':
                # Inner function to process one month for min or max
                def process_month (ds, month, flag, ds_accum_m):
                    ds_tmp = ds.isel(time_counter=month-1).rename({var_names[0]:var_names[0]+flag, var_names[1]:var_names[1]+flag})
                    ds_tmp = ds_tmp.drop_vars({'time_counter', 'time_centered'})
                    if ds_accum_m is None:
                        ds_accum_m = ds_tmp
                    else:
                        ds_accum_m += ds_tmp
                    return ds_accum_m
                ds_accum = [process_month(ds, months[n], time_flags[n], ds_accum[n]) for n in range(2)]
            else:
                # Annual average
                ndays = ds.time_centered.dt.days_in_month
                weights = ndays/ndays.sum()
                # Process one month at a time: this is more memory efficient than the built in functions, if not more code efficient!
                for t in range(months_per_file):
                    ds_tmp = ds.isel(time_counter=t)
                    for var in ds_tmp:
                        ds_tmp[var] = ds_tmp[var]*weights[t]
                    ds_tmp = ds_tmp.drop_vars({'time_counter', 'time_centered'})
                    if option == 'zonal_TS':
                        # Zonal mean - keep it simple - this is just for eyeball comparison with WOA, don't need to close a budget
                        ds_tmp = ds_tmp.reset_coords()
                        ds_tmp[lat_name] = ds_tmp[lat_name].where(ds_tmp[var_names[0]].sum(dim='deptht'))
                        x_name, y_name = xy_name(ds_tmp)
                        ds_tmp = ds_tmp.mean(dim=x_name).squeeze()
                        ds_tmp = ds_tmp.drop_vars({lon_name, bounds_lon})
                        ds_tmp = ds_tmp.set_coords(lat_name)
                    if ds_accum is None:
                        ds_accum = ds_tmp
                    else:
                        ds_accum += ds_tmp
        else:
            if config == 'UKESM1':
                # UKESM1 has 30-day months so don't need to worry about weights
                pass
            elif config == 'UKESM2':
                # As above, but only one month per file so have to process weights carefully
                weight = ds.time_centered.dt.days_in_month/ds.time_centered.dt.days_in_year*months_per_year
                for var in ds:
                    ds[var] = ds[var]*weight
            else:
                raise Exception('Unsure how to handle monthly files for config='+config)
            ds = ds.squeeze().drop_vars({'time_counter', 'time_centered'})
            if option == 'zonal_TS':
                ds = ds.reset_coords()
                ds[lat_name] = ds[lat_name].where(ds[var_names[0]].sum(dim='deptht'))
                x_name, y_name = xy_name(ds)
                ds = ds.mean(dim=x_name).squeeze()
                ds = ds.drop_vars({lon_name, bounds_lon})
                ds = ds.set_coords(lat_name)
            if ds_accum is None:
                ds_accum = ds
            else:
                ds_accum += ds
        ds.close()
    if option == 'seaice':
        ds_accum = ds_accum[0].merge(ds_accum[1])
    ds_avg = ds_accum/num_t
    if option == 'ismr':
        # Convert units
        ds_avg[var_names[0]] = (ds_avg[var_names[0]]*factor).assign_attrs(units='m/y of ice')

    print('Writing '+out_file)
    ds_avg.to_netcdf(out_file)
    ds_avg.close()


# Plot bottom T and S compared to Shenjie's obs.
def plot_evaluation_bottom_TS (in_file='bottom_TS_avg.nc', obs_file='/gws/ssde/j25b/terrafirma/kaight/input_data/OI_climatology_2D.nc', fig_name=None, ukesm_cbar=False):

    if not os.path.isfile(in_file):
        print('Warning: '+in_file+' does not exist. Skipping plot.')
        return

    # 3 choices for variable names
    var_names_all = [['tob', 'sob'], ['sbt', 'sbs'], ['thetaob_con', 'sob_abs']]
    var_names_obs = ['ct_bottom', 'sa_bottom']
    var_titles = ['Conservative temperature ('+deg_string+'C)', 'Absolute salinity']
    if ukesm_cbar:
        # Wider colourbars for UKESM which has more biases!
        vmin = [-2.5, 34.3]
        vmax = [3, 34.95]
        vdiff = [2, 0.5]
    else:
        vmin = [-2.5, 34.4]
        vmax = [2, 35]
        vdiff = [1, 0.5]
    subtitles = ['Model', 'Observations', 'Model bias']
    ctype = ['RdBu_r', 'RdBu_r', 'plusminus']

    # Read precomputed model fields
    ds_model = xr.open_dataset(in_file, decode_times=time_coder)
    for var_names in var_names_all:
        if var_names[0] in ds_model:
            break
    if 'x_grid_T_inner' in ds_model.dims:
        ds_model = ds_model.rename({'x_grid_T_inner':'x', 'y_grid_T_inner':'y'})
    ds_model = ds_model.assign({'ocean_mask':ds_model[var_names[0]].notnull()})
    ds_model = ds_model.swap_dims({'x':'x_grid_T', 'y':'y_grid_T'})

    # Read observations and interpolate to model grid
    ds_obs = xr.open_dataset(obs_file)
    def set_var (var_name):
        return xr.DataArray(ds_obs[var_name].data, coords=[ds_obs['latitude'].data, ds_obs['longitude'].data], dims=['lat', 'lon'])
    [temp, salt] = [set_var(var_names_obs[v]) for v in range(2)]
    ds_obs_rename = xr.Dataset({var_names[0]:temp, var_names[1]:salt})
    ds_obs_interp = interp_latlon_cf(ds_obs_rename, ds_model, method='bilinear', periodic_src=True, periodic_target=True)
    
    # Plot
    fig = plt.figure(figsize=(8,6))
    gs = plt.GridSpec(2,3)
    gs.update(left=0.1, right=0.9, bottom=0.05, top=0.9, wspace=0.1, hspace=0.3)
    for v in range(2):
        model_plot = ds_model[var_names[v]]
        obs_plot = ds_obs_interp[var_names[v]]
        data_plot = [model_plot, obs_plot, model_plot-obs_plot]
        vmin_tmp = [vmin[v], vmin[v], -1*vdiff[v]]
        vmax_tmp = [vmax[v], vmax[v], vdiff[v]]
        for n in range(3):
            ax = plt.subplot(gs[v,n])
            ax.axis('equal')
            img = circumpolar_plot(data_plot[n], ds_model, ax=ax, masked=True, make_cbar=False, title=subtitles[n], titlesize=14, vmin=vmin_tmp[n], vmax=vmax_tmp[n], ctype=ctype[n], lat_max=-63)
            if n != 1:
                cax = fig.add_axes([0.02+0.45*n, 0.57-0.49*v, 0.02, 0.3])
                plt.colorbar(img, cax=cax, extend='both')
        plt.text(0.5, 0.99-0.48*v, var_titles[v], ha='center', va='top', transform=fig.transFigure, fontsize=16)
    finished_plot(fig, fig_name=fig_name, dpi=300)


# Precompute the zonal mean T and S over the Southern Ocean (to 50S) from WOA 2023. Convert to TEOS-10 while we're at it.
def precompute_woa_zonal_mean (in_dir='./', out_file='woa_zonal_mean.nc'):

    import gsw

    var_names = ['t', 's']
    file_head = in_dir+'/'+'woa23_decav_'
    file_tail = '00_04.nc'

    print('Reading data')
    ds_out = None
    for var in var_names:
        file_path = file_head + var + file_tail
        ds = xr.open_dataset(file_path, decode_times=False)
        data = ds[var+'_an'].squeeze()
        if ds_out is None:
            ds_out = xr.Dataset({var:data})
        else:
            ds_out = ds_out.assign({var:data})
        ds.close()
    print('Converting to TEOS-10')
    # Now convert to TEOS-10
    pot_temp = ds_out[var_names[0]]
    prac_salt = ds_out[var_names[1]]
    depth_3d = xr.broadcast(ds_out['depth'], pot_temp)[0]
    abs_salt = gsw.SA_from_SP(prac_salt, depth_3d, ds_out['lon'], ds_out['lat'])
    con_temp = gsw.CT_from_pt(abs_salt, pot_temp)
    ds_out[var_names[0]] = con_temp.assign_attrs(long_name='conservative temperature, TEOS-10')
    ds_out[var_names[1]] = abs_salt.assign_attrs(long_name='absolute salinity, TEOS-10')
    print('Calculating zonal mean')
    # WOA grid is regular 0.25 deg spacing, so zonal mean is simple
    ds_out = ds_out.mean(dim='lon').squeeze()
    ds_out.to_netcdf(out_file)


# Plot zonally-averaged T and S compared to WOA 2023.
def plot_evaluation_zonal_TS (in_file='zonal_TS_avg.nc', obs_file='/gws/ssde/j25b/terrafirma/kaight/input_data/woa_zonal_mean.nc', fig_name=None):

    if not os.path.isfile(in_file):
        print('Warning: '+in_file+' does not exist. Skipping plot.')
        return

    var_names_all = [['thetao', 'so'], ['thetao_con', 'so_abs']]
    var_names_obs = ['t', 's']
    var_titles = ['Conservative temperature ('+deg_string+'C)', 'Absolute salinity']
    vmin = [-2.5, 34.3]
    vmax = [5, 35]
    vdiff = [0.75, 0.25]
    subtitles = ['Model', 'Observations', 'Model bias']
    ctype = ['RdBu_r', 'RdBu_r', 'plusminus']

    # Read precomputed model fields
    ds_model = xr.open_dataset(in_file, decode_times=time_coder)
    lon_name, lat_name = latlon_name(ds_model)
    x_name, y_name = xy_name(ds_model)
    # Make latitude, now zonally averaged, a dimension
    ds_model = ds_model.swap_dims({y_name:lat_name})
    # Remove masked latitudes at beginning and end
    ds_model = ds_model.where(ds_model[lat_name].notnull(), drop=True)
    for var_names in var_names_all:
        if var_names[0] in ds_model:
            break

    # Read observations and make sure naming conventions follow NEMO
    ds_obs = xr.open_dataset(obs_file, decode_times=False).drop_vars({'time'}).rename({'lat':lat_name, 'depth':'deptht'})
    for var_old, var_new in zip(var_names_obs, var_names):
        ds_obs = ds_obs.rename({var_old:var_new})
    # Now interpolate to model grid
    ds_obs_interp = ds_obs.interp_like(ds_model, method='linear')

    # Prepare cell edges for plotting
    def arr_edges (arr):
        data = arr.data
        return np.concatenate(([2*data[0]-data[1]], 0.5*(data[:-1] + data[1:]), [2*data[-1]-data[-2]]))
    lat_edges = arr_edges(ds_model[lat_name])
    depth_edges = arr_edges(ds_model['deptht'])

    # Plot
    fig = plt.figure(figsize=(11,6.5))
    gs = plt.GridSpec(2,3)
    gs.update(left=0.12, right=0.9, bottom=0.05, top=0.9, wspace=0.1, hspace=0.4)
    for v in range(2):
        model_plot = ds_model[var_names[v]]
        obs_plot = ds_obs_interp[var_names[v]]
        data_plot = [model_plot, obs_plot, model_plot-obs_plot]
        vmin_tmp = [vmin[v], vmin[v], -1*vdiff[v]]
        vmax_tmp = [vmax[v], vmax[v], vdiff[v]]
        for n in range(3):
            cmap = set_colours(data_plot[n], ctype=ctype[n], vmin=vmin_tmp[n], vmax=vmax_tmp[n])[0]
            ax = plt.subplot(gs[v,n])
            img = ax.pcolormesh(lat_edges, depth_edges*1e-3, data_plot[n], cmap=cmap, vmin=vmin_tmp[n], vmax=vmax_tmp[n])
            ax.set_ylim(ax.get_ylim()[::-1])
            ax.set_title(subtitles[n], fontsize=14)
            if n != 1:
                cax = fig.add_axes([0.02+0.45*n, 0.57-0.49*v, 0.02, 0.3])
                plt.colorbar(img, cax=cax, extend='both')
            latlon_axis(ax, 'lat', 'x')
            if n == 0:
                ax.set_ylabel('depth (km)')
            else:
                ax.set_yticklabels([])
        plt.text(0.5, 0.99-0.5*v, var_titles[v], ha='center', va='top', transform=fig.transFigure, fontsize=16)
    finished_plot(fig, fig_name=fig_name, dpi=300)


# Plot biases in 9 atmospheric variables for UKESM historical ensemble relative to ERA5 over 1979-2014.
# Each figure (1 per variable) will show the annual mean of both products, the annual mean bias, and the monthly mean bias x12.
def plot_ukesm_era5_atm_biases (era5_dir='/gws/ssde/j25b/terrafirma/kaight/NEMO_AIS/UKESM_forcing/ERA5_hourly/climatology/', ukesm_dir='/gws/ssde/j25b/terrafirma/kaight/NEMO_AIS/UKESM_forcing/ensemble_mean_climatology/', domain_cfg = '/gws/ssde/j25b/anthrofail/birgal/NEMO_AIS/bathymetry/domain_cfg-20260121.nc', fig_dir=None):

    era5_var = ['t2m', 'sph2m', 'msl', 'wind_speed', 'wind_angle', 'mtpr', 'msr', 'msdwswrf', 'msdwlwrf']
    ukesm_var = ['tair', 'qair', 'pair', 'wind_speed', 'wind_angle', 'precip', 'snow', 'swrad', 'lwrad']
    var_titles = ['Temperature at 2m (K)', 'Specific humidity at 2m (1)', 'Sea-level pressure (Pa)', 'Wind speed (m/s)', 'Wind angle (rad)', 'Total precip (kg/m2/s)', 'Snowfall (kg/m2/s)', 'Downwelling shortwave (W/m2)', 'Downwelling longwave (W/m2)']
    titles = [None, 'UKESM annual mean', 'ERA5 annual mean', 'Bias annual mean'] + ['Bias '+calendar.month_name[t+1][:3] for t in range(months_per_year)]
    num_var = len(era5_var)
    vmin = [None, None, None, None, None, None, None, None, None]
    vmax = [None, None, None, None, None, 5e-5, 5e-5, 150, None]
    vmin_diff = [-14, -1e-3, None, -4, None, -2e-5, -2e-5, -75, None]
    vmax_diff = [None, 1e-3, None, 4, None, 2e-5, 2e-5, None, None]
    era5_head = era5_dir + '/ERA5_'
    era5_tail = '_3-hourly_1979-2014_mean_monthly.nc'
    ukesm_tail = '_1979-2014_mean_monthly.nc'

    # Set up NEMO grid and surface mask
    ds_nemo = xr.open_dataset(domain_cfg).squeeze()
    sfc_mask = xr.where(ds_nemo['top_level']==1, 1, 0)

    # Set up two Datasets with all the 2D fields (unravelled in time) to interpolate in one go
    ds_era5 = None
    ds_ukesm = None
    for v in range(num_var):
        print('Reading '+ukesm_var[v])
        data_era5 = xr.open_dataset(era5_head+era5_var[v]+era5_tail).rename({'longitude':'lon', 'latitude':'lat'})[era5_var[v]]
        data_ukesm = xr.open_dataset(ukesm_dir+'/'+ukesm_var[v]+ukesm_tail).rename({'longitude':'lon', 'latitude':'lat'})[ukesm_var[v]]
        # Take annual means
        if ds_era5 is None:
            ds_era5 = xr.Dataset({ukesm_var[v]+'_mean':data_era5.mean(dim='month')})
            ds_ukesm = xr.Dataset({ukesm_var[v]+'_mean':data_ukesm.mean(dim='month')})
        else:
            ds_era5 = ds_era5.assign({ukesm_var[v]+'_mean':data_era5.mean(dim='month')})
            ds_ukesm = ds_ukesm.assign({ukesm_var[v]+'_mean':data_ukesm.mean(dim='month')})
        # Save each month individually
        for t in range(months_per_year):
            ds_era5 = ds_era5.assign({ukesm_var[v]+'_'+str(t+1).zfill(2):data_era5.isel(month=t)})
            ds_ukesm = ds_ukesm.assign({ukesm_var[v]+'_'+str(t+1).zfill(2):data_ukesm.isel(month=t)})
    # Now interpolate to NEMO grid and mask land and ice shelves
    print('Interpolating ERA5 to NEMO')
    ds_era5_interp = interp_latlon_cf(ds_era5, ds_nemo, periodic_src=True, method='bilinear').where(sfc_mask)
    print('Interpolating UKESM to NEMO')
    ds_ukesm_interp = interp_latlon_cf(ds_ukesm, ds_nemo, periodic_src=True, method='bilinear').where(sfc_mask)
    ds_bias = ds_ukesm_interp - ds_era5_interp

    # Plot one variable at a time
    # Top row: space for title and colourbars, UKESM annual mean, ERA5 annual mean, annual mean bias
    # Following 3 rows: monthly mean bias for each month
    for v in range(num_var):
        data_plot = [None, ds_ukesm_interp[ukesm_var[v]+'_mean'], ds_era5_interp[ukesm_var[v]+'_mean'], ds_bias[ukesm_var[v]+'_mean']] + [ds_bias[ukesm_var[v]+'_'+str(t+1).zfill(2)] for t in range(months_per_year)]
        fig = plt.figure(figsize=(7,8))
        gs = plt.GridSpec(4,4)
        gs.update(left=0.02, right=0.98, bottom=0.02, top=0.95, hspace=0.2, wspace=0)
        # Set consistent colour scale limits for absolute and difference plots
        vmin_tmp = np.amin([data_plot[1].min(), data_plot[2].min()]) if vmin[v] is None else vmin[v]
        vmax_tmp = np.amax([data_plot[1].max(), data_plot[2].max()]) if vmax[v] is None else vmax[v]
        vmin_diff_tmp = np.amin([data.min() for data in data_plot[3:]]) if vmin_diff[v] is None else vmin_diff[v]
        vmax_diff_tmp = np.amax([data.max() for data in data_plot[3:]]) if vmax_diff[v] is None else vmax_diff[v]
        for n in range(4):
            for m in range(4):
                index = n*4 + m
                if data_plot[index] is not None:
                    ax = plt.subplot(gs[n,m])
                    ax.axis('equal')
                    img = circumpolar_plot(data_plot[index], ds_nemo, ax=ax, masked=True, make_cbar=False, vmin=(vmin_tmp if index<3 else vmin_diff_tmp), vmax=(vmax_tmp if index<3 else vmax_diff_tmp), ctype=('viridis' if index<3 else 'plusminus'), title=titles[index], titlesize=11, shade_land=False)
                    if index == 1:
                        # Absolute colourbar
                        cax1 = fig.add_axes([0.02, 0.89, 0.23, 0.02])
                        plt.colorbar(img, cax=cax1, orientation='horizontal', extend=get_extend(vmin=vmin[v], vmax=vmax[v]))
                    elif index == 3:
                        # Difference colourbar
                        cax2 = fig.add_axes([0.02, 0.82, 0.23, 0.02])
                        plt.colorbar(img, cax=cax2, orientation='horizontal', extend=get_extend(vmin=vmin_diff[v], vmax=vmax_diff[v]))
        # Title on top left
        plt.text(0.01, 0.95, var_titles[v], fontsize=12, transform=fig.transFigure, ha='left', va='top')
        if fig_dir is None:
            fig_name = None
        else:
            fig_name = fig_dir + '/' + ukesm_var[v] + '_bias_ukesm_era5.png'
        finished_plot(fig, fig_name=fig_name)


# Plot sea ice concentration and thickness in Feb and Sept.
def plot_evaluation_seaice (config='NEMO_AIS', in_file='seaice_avg.nc', obs_file='/gws/ssde/j25a/bas_pog/tarlge/data/observations/HadISST2/HadISST.2.2.0.0_sea_ice_concentration.nc', fig_name=None):

    var_names = ['siconc', 'sivolu']
    var_titles = ['Sea ice concentration', 'Sea ice thickness (m)']
    time_flags = ['_min', '_max']
    time_titles = ['February', 'September']
    vmin = [0, 0]
    vmax = [1, 3]
    if config == 'NEMO_AIS':
        domain_cfg = '/gws/ssde/j25b/terrafirma/kaight/NEMO_AIS/domain_cfg-20260121.nc'
    elif config == 'UKESM1':
        raise Exception('CICE output not yet supported')
    siconc0 = 0.15

    # Read model
    ds_model = xr.open_dataset(in_file, decode_times=time_coder).squeeze()
    ds_domcfg = xr.open_dataset(domain_cfg).squeeze()
    sfc_mask = xr.where(ds_domcfg['top_level']==1, 1, 0)

    # Read obs
    ds_obs = xr.open_dataset(obs_file).rename({'longitude':'lon', 'latitude':'lat'})
    # Average over the months we want
    def obs_month_clim (month):
        return ds_obs['sic'].where(ds_obs['time'].dt.month==month, drop=True).mean(dim='time')
    obs_min = obs_month_clim(2)
    obs_max = obs_month_clim(9)
    ds_obs_minmax = xr.Dataset({var_names[0]+time_flags[0]:obs_min, var_names[0]+time_flags[1]:obs_max})
    # Interpolate to NEMO grid
    ds_obs_interp = interp_latlon_cf(ds_obs_minmax, ds_domcfg, periodic_src=True, method='bilinear').where(sfc_mask)

    fig = plt.figure(figsize=(6,6))
    gs = plt.GridSpec(2,2)
    gs.update(left=0.05, right=0.9, bottom=0.05, top=0.9, wspace=0.05, hspace=0.3)
    for n in range(len(var_names)):
        for m in range(len(time_flags)):
            data = ds_model[var_names[n]+time_flags[m]]
            # Set ocean cells with no sea ice to zero (masked in SI3)
            data = xr.where(data.isnull()*sfc_mask, 0, data)
            ax = plt.subplot(gs[n,m])
            ax.axis('equal')
            img = circumpolar_plot(data, ds_domcfg, ax=ax, masked=True, shade_land=False, make_cbar=False, title=time_titles[m], titlesize=12, vmin=vmin[n], vmax=vmax[n])
            if n == 0:
                # Contour observed ice edge in white
                lon_name, lat_name = latlon_name(ds_model)
                x, y = polar_stereo(ds_model[lon_name], ds_model[lat_name])
                ax.contour(x, y, ds_obs_interp[var_names[n]+time_flags[m]], levels=[siconc0], colors=('white'), linewidths=1, linestyles='solid')
            if m == 1:
                cax = fig.add_axes([0.905, 0.58-0.5*n, 0.03, 0.3])
                plt.colorbar(img, cax=cax, extend=('neither' if n==0 else 'max'))
            if n==1 and m==1:
                # Print real max
                plt.text(0.5, 0.5, 'max=\n'+str(round_to_decimals(data.max().item(),1))+' m', ha='center', va='center', transform=ax.transAxes, fontsize=9)
        plt.text(0.5, 0.95-0.48*n, var_titles[n], ha='center', va='bottom', transform=fig.transFigure, fontsize=14)
    finished_plot(fig, fig_name=fig_name, dpi=300)


# Make a massive timeseries plot as in plot_evaluation_timeseries_shelf, but with multiple simulations in different colours.
# in_dirs: list of directories corresopnding to the different experiments; each contains timeseries_file and hovmoller_file (which can be relative paths to account for subdirectories)
# labels: optional list of names for labelling each simulation; if not set, will choose default from base directory of in_dirs
# colours: optional list of colours (html colour names or rgb tubles) to plot; if not set, defaults will be chosen
# relative_years: whether to plot the years since the beginning instead of the real years in the date objects (default False); requires the simulations to all start at the same time unless different_start=True
# trim_shortest: whether to trim all the simulations to match the shortest one
def plot_timeseries_shelf_compare (in_dirs, labels=None, colours=None, timeseries_file='/files0/timeseries_T.nc', hovmoller_file='/files0/hovmollers.nc', obs_file_casts='/gws/ssde/j25b/terrafirma/kaight/input_data/OI_climatology_casts.nc', fig_name=None, relative_years=False, different_start=False, trim_shortest=False, dpi=300, smooth=None):

    regions = ['all', 'larsen', 'filchner_ronne', 'east_antarctica', 'amery', 'ross', 'west_antarctica', 'dotson_cosgrove']    
    var_names = ['massloss', 'shelf_bwtemp', 'shelf_bwsalt']
    var_names_ASE = ['massloss', 'shelf_temp', 'shelf_salt']
    var_names_obs = [None, 'ct', 'sa']
    units = ['Gt/y', deg_string+'C', gkg_string]
    var_titles = ['Basal mass loss\n('+units[0]+')', 'Temperature ('+units[1]+')\n on continental shelf', 'Salinity on\n continental shelf']
    num_regions = len(regions)
    num_var = len(var_names)
    if smooth == None:
        smooth = 2*months_per_year
    num_sim = len(in_dirs)

    if labels is None:
        # Set default labels: extract base directory for each
        labels = [in_dir.split('/')[-2] for in_dir in in_dirs]
    if colours is None:
        # Set default colours
        colours = default_colours(num_sim)

    # Open all the files into lists of xarray Datasets
    ds = []
    ds_hov_full = []
    for in_dir in in_dirs:
        ds.append(xr.open_dataset(in_dir+timeseries_file, decode_times=time_coder))
        if hovmoller_file is not None:
            ds_hov_full.append(xr.open_dataset(in_dir+hovmoller_file, decode_times=time_coder))
    # Take time-mean of Hovmollers over correct period
    if trim_shortest:
        num_t = np.amin([ds_tmp.sizes['time_centered'] for ds_tmp in ds_hov_full])
        if hovmoller_file is not None:
            ds_hov = [ds_tmp.isel(time_centered=slice(0,num_t)).mean(dim='time_centered') for ds_tmp in ds_hov_full]
    else:
        if hovmoller_file is not None:
            ds_hov = [ds_tmp.mean(dim='time_centered') for ds_tmp in ds_hov_full]
    if hovmoller_file is not None:
        ds_obs = xr.open_dataset(obs_file_casts, decode_times=time_coder)

    if relative_years:
        year0 = None
        time_all = []
        for ds_tmp in ds:
            time, year0_tmp = time_in_years(ds_tmp, return_year0=True)
            if year0 is not None and year0 != year0_tmp and not different_start:
                raise Exception('Simulations do not all start at the same time: '+str(year0)+' vs '+str(year0_tmp))
            time_all.append(time)
            year0 = year0_tmp
        time_start = 0
        if trim_shortest:
            time_end = np.amin([time[-1] for time in time_all])
        else:
            time_end = np.amax([time[-1] for time in time_all])
    else:
        # Find time bounds
        time_start = np.amin([ds_tmp['time_centered'][0] for ds_tmp in ds])
        if trim_shortest:
            time_end = np.amin([ds_tmp['time_centered'][-1] for ds_tmp in ds])
        else:
            time_end = np.amax([ds_tmp['time_centered'][-1] for ds_tmp in ds])

    # Make plot
    fig = plt.figure(figsize=(14,7.5))
    rows = num_regions//2
    columns = num_var*4*2 + 2
    gs = plt.GridSpec(rows, columns)
    gs.update(left=0.01, right=0.99, bottom=0.12, top=0.92, hspace=0.18, wspace=3)
    for r in range(num_regions):
        for v in range(num_var):
            y0 = 1 + (4*num_var+1)*(r//rows) + v*4
            ax = plt.subplot(gs[r%rows, y0:y0+4])
            var = regions[r]+'_'
            if regions[r] == 'dotson_cosgrove':
                var += var_names_ASE[v]
                hovmoller = v > 0
            else:
                var += var_names[v]
                hovmoller = False
            if not hovmoller:
                # Simple timeseries
                for n in range(num_sim):
                    # Plot 2-year running mean
                    data_smoothed = moving_average(ds[n][var], smooth)
                    if relative_years:
                        time_smoothed = time_in_years(data_smoothed)
                        ax.plot(time_smoothed, data_smoothed, color=colours[n], linewidth=1.5, label=labels[n])
                    else:
                        try:
                            ax.plot(data_smoothed.time_centered, data_smoothed, color=colours[n], linewidth=1.5, label=labels[n])
                        except(TypeError):
                            ax.plot_date(data_smoothed.time_centered, data_smoothed, '-', color=colours[n], linewidth=1.5, label=labels[n])
                # Plot obs
                if 'massloss' in var:
                    obs_mean = adusumilli_melt[regions[r]]
                    obs_std = adusumilli_std[regions[r]]                
                else:
                    if 'temp' in var:
                        m = 0
                    elif 'salt' in var:
                        m = 1
                    obs_mean = zhou_TS[regions[r]][m]
                    obs_std = zhou_TS_std[regions[r]][m]
                ax.axhline(obs_mean, color='blue', linestyle='dashed', linewidth=1, label='Observations')
                ax.axhspan(obs_mean-obs_std, obs_mean+obs_std, color='DodgerBlue', alpha=0.1)
                ax.set_xlim([time_start, time_end])
                if r%rows == rows-1:
                    ax.tick_params(axis='x', labelrotation=90)
                    if y0 == 1:
                        ax.set_xlabel('Years')
                else:
                    ax.set_xticklabels([])
            else:
                if hovmoller_file is None:
                    continue
                for n in range(num_sim):
                    depth = ds_hov[n]['deptht']
                    depth_masked = depth.where(ds_hov[n][var].notnull())
                    ax.plot(ds_hov[n][var], depth, color=colours[n], label=labels[n], linewidth=1.5)
                # Plot obs
                obs_mean = ds_obs[var_names_obs[v]+'_cast_'+regions[r]]
                obs_err = ds_obs[var_names_obs[v]+'_mse_cast_'+regions[r]]
                obs_min = obs_mean-obs_err
                obs_max = obs_mean+obs_err
                obs_depth = ds_obs['pressure']
                ax.fill_betweenx(obs_depth, obs_min, obs_max, color='DodgerBlue', alpha=0.1)
                ax.plot(obs_mean, obs_depth, color='blue', linestyle='dashed', linewidth=1, label='Observations')
                ax.set_ylim([depth_masked.max(), depth_masked.min()])
                if v == 2:
                    ax.set_yticklabels([])
                    ax.set_ylabel('depth (m)')
                ax.set_xlabel(units[v])
            ax.grid(linestyle='dotted')
            ax.tick_params(axis='both', labelsize=7)
            if r%(rows) == 0:
                # Variable title and units on top
                ax.set_title(var_titles[v], fontsize=11)
            if v == 0:
                # Label region on the left
                plt.text(-0.3, 0.5, region_names[regions[r]], fontsize=10, ha='center', va='center', transform=ax.transAxes, rotation=90)
            else:
                # Label depth
                if r == 0:
                    depth_label = '(bottom)'
                elif hovmoller:
                    depth_label = '(cast; time-mean)'
                else:
                    depth_label = ''
                    xpos = 0
                plt.text(0.05, 0.05, depth_label, fontsize=8, ha='left', va='bottom', transform=ax.transAxes)
            if r == num_regions-1 and v == num_var-1:
                # Legend at bottom
                ax.legend(loc='lower center', bbox_to_anchor=(-2.75, -0.7), ncol=num_sim+1, fontsize=11)
    finished_plot(fig, fig_name=fig_name, dpi=dpi)


# Plot bottom T and S biases (compared to Shenjie's obs) for the 4 combinations of bias corrected forcing.
def plot_bottom_TS_bias_corr (base_dir='./', in_dirs=['EXP_cx209_bdry/', 'EXP_th_bc_cx209/', 'EXP_wd_bc_cx209/', 'EXP_cx209_bias/'], in_file='files0/bottom_TS_avg_FRISP.nc', obs_file='/gws/ssde/j25b/terrafirma/kaight/input_data/OI_climatology_2D.nc', fig_name=None):

    var_names = ['sbt', 'sbs']
    var_names_obs = ['ct_bottom', 'sa_bottom']
    var_titles = ['Temperature', 'Salinity']
    vdiff = [1, 0.5]
    subtitles = ['Uncorrected\nforcing', 'Thermo\ncorrected', 'Coastal winds\ncorrected', 'Both\ncorrected']
    suptitle = 'Biases in bottom hydrography (vs Zhou 2025)'
    num_var = len(var_names)
    num_sim = len(in_dirs)

    # Read precomputed model fields
    ds_model_all = []
    for in_dir in in_dirs:
        ds_model = xr.open_dataset(in_dir+in_file, decode_times=time_coder)
        ds_model = ds_model.rename({'x_grid_T_inner':'x', 'y_grid_T_inner':'y'})
        ds_model = ds_model.assign({'ocean_mask':ds_model[var_names[0]].notnull()})
        ds_model = ds_model.swap_dims({'x':'x_grid_T', 'y':'y_grid_T'})
        ds_model_all.append(ds_model)

    # Read observations and interpolate to model grid
    ds_obs = xr.open_dataset(obs_file)
    def set_var (var_name):
        return xr.DataArray(ds_obs[var_name].data, coords=[ds_obs['latitude'].data, ds_obs['longitude'].data], dims=['lat', 'lon'])
    [temp, salt] = [set_var(var_names_obs[v]) for v in range(2)]
    ds_obs_rename = xr.Dataset({var_names[0]:temp, var_names[1]:salt})
    ds_obs_interp = interp_latlon_cf(ds_obs_rename, ds_model_all[0], method='bilinear', periodic_src=True, periodic_target=True)

    # Plot
    fig = plt.figure(figsize=(10,5.5))
    gs = plt.GridSpec(num_var,num_sim)
    gs.update(left=0.15, right=0.9, bottom=0.03, top=0.8, wspace=0.1, hspace=0.1)
    for v in range(num_var):
        for n in range(num_sim):
            data_plot = ds_model_all[n][var_names[v]] - ds_obs_interp[var_names[v]]
            ax = plt.subplot(gs[v,n])
            ax.axis('equal')
            img = circumpolar_plot(data_plot, ds_model_all[0], ax=ax, masked=True, make_cbar=False, title='', vmin=-1*vdiff[v], vmax=vdiff[v], ctype='plusminus', lat_max=-63)
            if v == 0:
                ax.set_title(subtitles[n], y=1.02, fontsize=14)
            if n == 0:
                plt.text(-0.03, 0.5, var_titles[v], fontsize=15, ha='right', va='center', transform=ax.transAxes)
            if n == num_sim-1:
                cax = fig.add_axes([0.92, 0.47-0.4*v, 0.015, 0.3])
                plt.colorbar(img, cax=cax, extend='both')
    plt.suptitle(suptitle, fontsize=18)
    finished_plot(fig, fig_name=fig_name, dpi=300)


def plot_FW_comparison (fig_name=None):

    ukesm1_dir = '/gws/ssde/j25b/terrafirma/kaight/overshoots/cs495/'
    ukesm2_dir = '/gws/ssde/j25b/terrafirma/kaight/UKESM2/ea230/'
    var_names = ['all_massloss', 'all_seaice_meltfreeze',  'all_pminuse', 'all_iceberg_melt','all_runoff']
    var_titles = ['Ice shelves', 'Sea ice', 'Precip - evap', 'Icebergs', 'Surface melt']
    factors = [rho_fw/rho_ice*1e6/sec_per_year] + 4*[1e-3/sec_per_year]
    colours = [(0.6,0.6,0.6), (0.8,0.47,0.65), (0,0.62,0.45), (0.9,0.62,0), (0,0.45,0.7)]
    units = 'mSv'
    smooth = 24
    num_vars = len(var_names)

    def read_data (in_dir, v):
        if var_names[v] == 'all_massloss':
            if 'cs495' in in_dir:
                timeseries_file = 'timeseries.nc'
            else:
                timeseries_file = 'timeseries_T.nc'
        else:
            timeseries_file = 'timeseries_sfc.nc'
        ds = xr.open_dataset(in_dir+timeseries_file, decode_times=time_coder)
        data = moving_average(ds[var_names[v]]*factors[v], smooth)
        time = time_in_years(data)
        return xr.DataArray(data.values, coords={'years':time})
    data_ukesm1 = []
    data_ukesm2 = []
    for v in range(num_vars):
        data_ukesm1.append(read_data(ukesm1_dir, v))
        data_ukesm2.append(read_data(ukesm2_dir, v))

    fig, axes = plt.subplots(3, 1, figsize=(6,8))
    for v in range(num_vars):
        data_plot = [data_ukesm1[v], data_ukesm2[v], data_ukesm2[v]-data_ukesm1[v].isel(years=slice(0,data_ukesm2[v].sizes['years']))]
        for m in range(3):
            axes[m].plot(data_plot[m].years, data_plot[m], color=colours[v], label=var_titles[v])
            axes[m].grid(linestyle='dotted')
    axes[m].axhline(0, color='black')
    axes[0].set_title('UKESM1.2 piControl (cs495)')
    axes[0].set_ylabel(units)
    axes[1].set_title('UKESM2 piControl (ea230)')
    axes[2].set_title('UKESM2 - UKESM1.2')
    axes[2].set_xlabel('Years')
    axes[0].legend()
    plt.suptitle('Freshwater sources on Antarctic continental shelf')        
    plt.tight_layout()
    finished_plot(fig, fig_name=fig_name, dpi=300)


def plot_orca_timeseries (suite_ids, fig_dir='./', gtypes=None, colours=None, smooth=None):

    timeseries_types = {'T': ['SO_temp', 'all_shelf_bwtemp', 'all_shelf_bwsalt'],
                        'U': ['drake_passage_transport']}
    if colours is None and len(suite_ids) > len(line_colours):
        colours = plt.colormaps['hsv'](np.linspace(0, 0.9, len(suite_ids)))
    if gtypes is None:
        gtypes = timeseries_types
    if smooth is None:
        smooth = 60
        
    for gtype in gtypes:
        for var_name in timeseries_types[gtype]:
            if fig_dir is None:
                fig_name = None
            else:
                fig_name = fig_dir+'/'+var_name+'.png'
            timeseries_by_expt(var_name, suite_ids, timeseries_file='timeseries_'+gtype+'.nc', smooth=smooth, fig_name=fig_name, colours=colours)


def plot_orca_TS_profiles (suite_ids, fig_dir='./', colours=None, num_years=30, option='last'):

    var_names = ['temp', 'salt']
    var_titles = ['Temperature ('+deg_string+'C)', 'Salinity (psu)']
    regions = ['ross', 'filchner_ronne', 'west_antarctica', 'east_antarctica']
    num_var = len(var_names)
    num_regions = len(regions)
    num_sim = len(suite_ids)
    if colours is None:
        colours = default_colours(num_sim)

    # Open all the Hovmoller files
    ds_full = [xr.open_dataset(suite+'/hovmollers.nc', decode_times=time_coder) for suite in suite_ids]
    # Take time-mean over correct period
    if option == 'first':
        t_start = 0
        t_end = num_years*months_per_year
    elif option == 'last':
        t_start = -1*num_years*months_per_year
        t_end = None
    else:
        raise Exception('Invalid option '+option)
    ds = [ds_tmp.isel(time_centered=slice(t_start,t_end)).mean(dim='time_centered') for ds_tmp in ds_full]

    for v in range(num_var):
        fig = plt.figure(figsize=(8,8))
        gs = plt.GridSpec(2,2)
        gs.update(left=0.1, right=0.95, bottom=0.1, top=0.95, hspace=0.2, wspace=0.15)
        for r in range(num_regions):
            ax = plt.subplot(gs[r//2, r%2])
            var = regions[r]+'_shelf_'+var_names[v]
            for n in range(num_sim):
                depth = ds[n]['deptht']
                ax.plot(ds[n][var], depth, color=colours[n], label=suite_ids[n], linewidth=1.5)
            ax.set_ylim([1000, 0])
            ax.set_title(region_names[regions[r]]+' continental shelf', fontsize=14)
            if r == 0:
                ax.set_ylabel('depth (m)', fontsize=12)
            if r == 2:
                ax.set_xlabel(var_titles[v], fontsize=12)
            ax.grid(linestyle='dotted')
        ax.legend(loc='lower center', bbox_to_anchor=(-0.1, -0.25), ncol=num_sim, fontsize=12)
        if fig_dir is None:
            fig_name = None
        else:
            fig_name = fig_dir+'/'+var+'_profiles.png'
        finished_plot(fig, fig_name=fig_name)
        

    
    

                
                    
    
        
                    
                    
                    
                    
        
        
        
        

    
    

    

    
    
    
