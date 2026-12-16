import xarray as xr
import numpy as np
import os
import glob
import warnings
from .constants import region_points, region_names, rho_fw, rho_ice, sec_per_year, deg_string, gkg_string, drake_passage_lon0, drake_passage_lat_bounds
from .utils import add_months, closest_point, month_convert, bwsalt_abs, xy_name, area_name, dz_name, latlon_name
from .grid import single_cavity_mask, region_mask, calc_geometry, make_mask_3d
from .diagnostics import transport, gyre_transport, thermocline
time_coder = xr.coders.CFDatetimeCoder(use_cftime=True)

# Calculate a timeseries of the given preset variable from an xarray Dataset of NEMO output (must have halo removed). Returns DataArrays of the timeseries data, the associated time values, and the variable title. Specify whether there is a halo (true for periodic boundaries in NEMO 3.6).
# Preset variables include:
# <region>_massloss: basal mass loss from the given ice shelf or region of multiple ice shelves (eg brunt, amundsen_sea)
# <region>_draft: area-averaged ice draft from the given ice shelf or region of multiple ice shelves - only useful if there's a coupled ice sheet
# <region>_bwtemp, <region>_bwsalt: area-averaged bottom water temperature or salinity from the given region or cavity (eg ross_cavity, ross_shelf, ross)
# <region>_sst, <region>_sss: area-averaged SST or SSS for the given region (cavities will be masked)
# <region>_bwSA: as for bwsalt, but convert from practical salinity (assumes NEMO3.6 input) to absolute salinity
# <region>_temp, <region>_salt: volume-averaged temperature or salinity from the given region or cavity
# <region>_temp_btw_xxx_yyy_m, <region>_salt_btw_xxx_yyy_m: volume-averaged temperature or salinity from the given region or cavity, between xxx and yyy metres (positive integers, shallowest first)
# <var>_at_tmax_below_<depth_<lon>_<lat>: properties at depth of the temperature maximum below the given depth, at the given longitude and latitude. Examples of the format are: depth 100m, lon 80W or 90E, lat 70S. var can be temp, salt, depth.
# drake_passage_transport: zonal transport across Drake Passage (need to pass path to domain_cfg)
# <region>_iceberg_melt: iceberg melt flux integrated over the given region
# <region>_pminuse: precipitation minus evaporation integrated over the given region
# <region>_runoff: runoff integrated over the given region
# <region>_seaice_meltfreeze: sea ice to ocean water flux (melting minus freezing) integrated over the given region
# hice_max: thickest sea ice in domain
# Inputs:
# name_remapping: optional dictionary of dimensions and variable names that need to be remapped to match the code below (depends on the runset)
# nemo_mesh: optional string of the location of a bathymetry meshmask file for calculating the region masks (otherwise calculates it from ds_nemo)
def calc_timeseries (var, ds_nemo, name_remapping='', nemo_mesh='', 
                     domain_cfg='/gws/ssde/j25b/terrafirma/kaight/input_data/grids/domcfg_eORCA1v2.2x.nc', halo=True, periodic=True):

    # Remap NetCDF variable names to match the generalized case:
    if name_remapping:
        try:
            ds_nemo = ds_nemo.rename(name_remapping)
        except: # if it doesn't seem to need to be renamed, continue looping through
            pass

    x_name, y_name = xy_name(ds_nemo)
    
    # Parse variable name
    factor = 1
    region_type = None
    region = None
    nemo_var = None
    if var.endswith('_massloss'):
        option = 'area_int'
        region = var[:var.index('_massloss')]
        region_type = 'cavity'
        nemo_var = 'sowflisf'
        # Convert from kg/s to Gt/y and swap sign
        factor = -rho_ice/rho_fw*1e-12*sec_per_year
        units = 'Gt/y'
        title = 'Basal mass loss'
    elif var.endswith('_draft'):
        option = 'area_avg'
        region = var[:var.index('_draft')]
        region_type = 'cavity'
        nemo_var = 'draft'  # Will trigger a special case later
        units = 'm'
        title = 'Mean ice draft'
    elif var.endswith('_bwtemp'):
        option = 'area_avg'
        region = var[:var.index('_bwtemp')]
        nemo_var = 'tob'
        units = deg_string+'C'
        title = 'Bottom temperature'
    elif var.endswith('_bwsalt'):
        option = 'area_avg'
        region = var[:var.index('_bwsalt')]
        nemo_var = 'sob'
        units = gkg_string
        title = 'Bottom salinity'
    elif var.endswith('_bwSA'):
        option = 'area_avg'
        region = var[:var.index('_bwSA')]
        nemo_var = 'bwSA'  # will trigger special case
        units = gkg_string
        title = 'Bottom salinity'
    elif var.endswith('_sst'):
        option = 'area_avg'
        region = var[:var.index('_sst')]
        nemo_var = 'sst' # will trigger special case
        units = deg_string+'C'
        title = 'Sea surface temperature'
    elif var.endswith('_sss'):
        option = 'area_avg'
        region = var[:var.index('_sss')]
        nemo_var = 'sss' # will trigger special case
        units = gkg_string
        title = 'Sea surface salinity'
    elif var.endswith('_ssh'):
        option = 'area_avg'
        region = var[:var.index('_ssh')]
        nemo_var = 'zos'
        units = 'm'
        title = 'Sea surface height'
    elif var.endswith('_temp'):
        option = 'volume_avg'
        region = var[:var.index('_temp')]
        nemo_var = 'thetao'
        units = deg_string+'C'
        title = 'Volume-averaged temperature'
    elif var.endswith('_salt'):
        option = 'volume_avg'
        region = var[:var.index('_salt')]
        nemo_var = 'so'
        units = gkg_string
        title = 'Volume-averaged salinity'
    elif '_temp_btw_' in var:
        option = 'avg_btw_depths'
        region = var[:var.index('_temp_btw_')]
        z_vals = var[len(region+'_temp_btw_'):-1]
        z_shallow = int(z_vals[:z_vals.index('_')])
        z_deep = int(z_vals[z_vals.index('_')+1:])
        nemo_var = 'thetao'
        title = 'Average temperature between '+str(z_shallow)+'-'+str(z_deep)+'m'
        units = deg_string+'C'
    elif '_salt_btw_' in var:
        option = 'avg_btw_depths'
        region = var[:var.index('_salt_btw_')]
        z_vals = var[len(region+'_salt_btw_'):-1]
        z_shallow = int(z_vals[:z_vals.index('_')])
        z_deep = int(z_vals[z_vals.index('_')+1:])
        nemo_var = 'so'
        title = 'Average salinity between '+str(z_shallow)+'-'+str(z_deep)+'m'
        units = gkg_string
    elif '_at_tmax_below_' in var:
        option = 'at_tmax'
        var_type = var[:var.index('_at_tmax_below_')]
        if var_type == 'temp':
            nemo_var = 'thetao'
            title = 'Maximum temperature'
            units = deg_string+'C'        
        elif var_type == 'salt':
            nemo_var = 'so'
            title = 'Salinity at temperature maximum'
            units = 'psu'
        elif var_type == 'depth':
            nemo_var = 'deptht'
            title = 'Depth of temperautre maximum'
            units = 'm'
        substr = var[len(var_type+'_at_tmax_below_'):].split('_')
        if not substr[0].endswith('m'):
            raise Exception('Invalid depth format for '+var)
        z_shallow = int(substr[0][:-1])
        if substr[1].endswith('W'):
            lon0 = -1*int(substr[1][:-1])
        elif substr[1].endswith('E'):
            lon0 = int(substr[1][:-1])
        else:
            raise Exception('Invalid longitude format for '+var)
        if substr[2].endswith('S'):
            lat0 = -1*int(substr[2][:-1])
        elif substr[2].endswith('N'):
            lat0 = int(substr[2][:-1])
        else:
            raise Exception('Invalid latitude format for '+var)
        title += ' below '+substr[0]+' at '+substr[1]+', '+substr[2]
    elif var == 'drake_passage_transport':
        lon0 = drake_passage_lon0
        lat_bounds = drake_passage_lat_bounds
        lat0 = None
        lon_bounds = None
        option = 'transport'
        units = 'Sv'
        title = 'Drake Passage Transport'
    elif var == 'weddell_gyre_transport':
        region = 'weddell_gyre'
        option = 'gyre_transport'
        units = 'Sv'
        title = 'Weddell Gyre Transport'
    elif var == 'ross_gyre_transport':
        region = 'ross_gyre'
        option = 'gyre_transport'
        units = 'Sv'
        title = 'Ross Gyre Transport'
    elif var.endswith('_iceberg_melt'):
        option = 'area_int'
        region = var[:var.index('_iceberg_melt')]
        region_type = 'shelf'
        nemo_var = 'ficeberg'
        # Convert from kg/s to m^3/y
        factor = 1e-3*sec_per_year
        units = 'm^3/y'
        title = 'Iceberg melt'
    elif var.endswith('_pminuse'):
        option = 'area_int'
        region = var[:var.index('_pminuse')]
        region_type = 'shelf'
        nemo_var = 'pminuse'  # Will trigger special case to do pr+prsn-evs unless soemp_oce exists
        factor = 1e-3*sec_per_year
        units = 'm^3/y'
        title = 'Precipitation minus evaporation'
    elif var.endswith('_runoff'):
        option = 'area_int'
        region = var[:var.index('_runoff')]
        region_type = 'shelf'
        nemo_var = 'friver'
        factor = 1e-3*sec_per_year
        units = 'm^3/y'
        title = 'Runoff'
    elif var.endswith('_seaice_meltfreeze'):
        option = 'area_int'
        region = var[:var.index('_seaice_meltfreeze')]
        region_type = 'shelf'
        nemo_var = 'fsitherm'
        factor = 1e-3*sec_per_year
        units = 'm^3/y'
        title = 'Sea ice melting minus freezing'
    elif var.endswith('_thermocline'):
        option   = 'area_avg'
        region   = var[:var.index('_thermocline')]
        title    = 'Mean thermocline depth'
        nemo_var = 'thetao'
        units    = 'm'
    elif var == 'hice_max':
        option = 'max'
        nemo_var = 'sithic'
        units = 'm'
        title = 'Maximum sea ice thickness in domain'

    if var == 'drake_passage_transport' and 'e2u' not in ds_nemo:
        # Need to add e2u from domain_cfg
        ds_domcfg = xr.open_dataset(domain_cfg, decode_times=time_coder).squeeze()
        if ds_nemo.sizes[y_name] < ds_domcfg.sizes[y_name]:
            # The NEMO dataset was trimmed (eg by MOOSE for UKESM) to the southernmost latitudes. Do the same for domain_cfg.
            ds_domcfg = ds_domcfg.isel({y_name:slice(0, ds_nemo.sizes[y_name])})
        if ds_domcfg.sizes[x_name] == ds_nemo.sizes[x_name] + 2:
            # Remove the halo
            ds_domcfg = ds_domcfg.isel({x_name:slice(1,-1)})
            if not halo:
                # Didn't expect to have to do this
                warnings.warn('Warning: unexpected halo on domain_cfg '+domain_cfg)
        elif halo:
            warnings.warn('Warning: unexpected lack of halo on domain_cfg '+domain_cfg)                                
        ds_nemo = ds_nemo.assign({'e2u':ds_domcfg['e2u']})

    if var.endswith('_thermocline'):
        if nemo_mesh:
            kwargs = {'mesh_mask':nemo_mesh}
        else:
            kwargs = {}
        ds_nemo['thermocline_depth'] = thermocline(ds_nemo[nemo_var], **kwargs)

    # Some variables have 2-3 equivalent options - allow for any
    def swap_var (nemo_var, var_alt):
        if nemo_var not in ds_nemo:
            if isinstance(var_alt, str):
                var_alt = [var_alt]
            found = False
            for var in var_alt:
                if var in ds_nemo:
                    nemo_var = var
                    found = True
                    break
            if not found:
                raise KeyError('Missing variable '+nemo_var+' or alternative')
        return nemo_var
    for var_check, var_alt in zip(['sowflisf', 'tob', 'sob', 'thetao', 'so'], [['fwfisf','sowflisf_cav'], ['thetaob_con', 'sbt'], ['sob_abs', 'sbs'], 'thetao_con', 'so_abs']):
        if nemo_var == var_check:
            nemo_var = swap_var(nemo_var, var_alt)
            if nemo_var == 'fwfisf':
                # Also swap sign
                factor *= -1
    if nemo_var in ['sowflisf','sowflisf_cav'] and ds_nemo[nemo_var].mean()*factor < 0:
        # Ice shelf bmb sign convention changed between UKESM1 and UKESM2
        factor *= -1
        if halo:
            # Red flag - is this actually UKESM1?
            print('Warning: swapping sign on sowflisf. If this is a UKESM2 config, should have halo=False.')
            
    if 'x_grid_T_inner' in ds_nemo.dims:
        ds_nemo = ds_nemo.swap_dims({'x_grid_T_inner':'x_grid_T', 'y_grid_T_inner':'y_grid_T'})

    # Select region
    # First check for longitude bounds: last character is W or E, and second last character is a number
    lon_bounds_region = None
    if region is not None:
        if region.endswith('W') or region.endswith('E'):
            try:
                test = int(region[-2])  # Will jump to except if the second last character isn't a number
                # Extract longitude bounds, starting at the end and stripping them off
                lon_bounds_region = []
                for n in range(2):
                    i = region.rfind('_')
                    x_str = region[i+1:]
                    region = region[:i]
                    if x_str.endswith('W'):
                        x_factor = -1
                    elif x_str.endswith('E'):
                        x_factor = 1
                    else:
                        raise Exception('Weird longitude bound '+x_str)
                    x = x_factor*int(x_str[:-1])
                    lon_bounds_region.insert(0, x)
            except(ValueError):
                pass
    
    if region is not None and 'gyre' not in region:
        if region_type is None:
            if region.endswith('cavity'):
                region = region[:region.index('_cavity')]
                region_type = 'cavity'
            elif region.endswith('shelf'):
                region = region[:region.index('_shelf')]
                region_type = 'shelf'
            elif region == 'SO':
                region_type = 'full'
            else:
                region_type = 'all'
        if region in region_points and region_type == 'cavity':
            # Single ice shelf
            if nemo_mesh:
                nemo_file = xr.open_dataset(domain_cfg, decode_times=time_coder)
                mask, _, region_name = single_cavity_mask(region, nemo_file, return_name=True)
            else:
                mask, ds_nemo, region_name = single_cavity_mask(region, ds_nemo, return_name=True)
        else:
            if nemo_mesh:
                nemo_file = xr.open_dataset(domain_cfg, decode_times=time_coder)
                mask, _, region_name = region_mask(region, nemo_file, option=region_type, return_name=True, lon_bounds=lon_bounds_region)
                print(region_name)
            else:
                mask, ds_nemo, region_name = region_mask(region, ds_nemo, option=region_type, return_name=True, lon_bounds=lon_bounds_region)
      
        title += ' for '+region_name

    if region is None:
        mask = 1

    if option == 'area_int':
        # Area integral
        dA = ds_nemo[area_name(ds_nemo)]*mask
        if nemo_var == 'pminuse':
            if 'soemp_oce' in ds_nemo:
                data_xy = -1*ds_nemo['soemp_oce']
            else:
                data_xy = ds_nemo['pr'] + ds_nemo['prsn'] - ds_nemo['evs']
        else:
            data_xy = ds_nemo[nemo_var]
        data = (data_xy*dA).sum(dim=[x_name, y_name])
    elif option == 'area_avg':
        # Area average
        dA = ds_nemo[area_name(ds_nemo)]*mask
        if nemo_var == 'draft':
            data_xy = calc_geometry(ds_nemo, keep_time_dim=True)[1]
        elif nemo_var == 'bwSA':
            data_xy = bwsalt_abs(ds_nemo)
        elif nemo_var == 'sst':
            try:
                data_xy = ds_nemo['thetao'].isel(deptht=0)
            except(KeyError):
                data_xy = ds_nemo['thetao_con'].isel(deptht=0)
        elif nemo_var == 'sss':
            try:
                data_xy = ds_nemo['so'].isel(deptht=0)
            except(KeyError):
                data_xy = ds_nemo['so_abs'].isel(deptht=0)
        elif var.endswith('_thermocline'):
            # need to use the actual area of grid cells where thermocline was able to be calculated, so dA_actual < dA
            data_xy = ds_nemo['thermocline_depth']
            dA = xr.where(~np.isnan(data_xy), dA, 0)
        else:
            data_xy = ds_nemo[nemo_var]
        data = (data_xy*dA).sum(dim=[x_name, y_name])/dA.sum(dim=[x_name, y_name])
    elif option == 'volume_avg':
        # Volume average
        # First need a 3D mask
        mask_3d = make_mask_3d(mask, ds_nemo)
        dV = ds_nemo[area_name(ds_nemo)]*ds_nemo[dz_name(ds_nemo)]*mask_3d
        data = (ds_nemo[nemo_var]*dV).sum(dim=[x_name, y_name,'deptht'])/dV.sum(dim=[x_name, y_name, 'deptht'])
    elif option == 'avg_btw_depths':
        # Volume average between two depths
        # Create an extra mask to multiply dV with, which is 1 between the two depths and 0 otherwise
        depth_below = ds_nemo[dz_name(ds_nemo)].cumsum(dim='deptht')
        depth_above = depth_below.shift(deptht=1, fill_value=0)
        depth_centres = 0.5*(depth_above + depth_below)
        mask_depth = xr.where((depth_centres >= z_shallow)*(depth_centres <= z_deep), 1, 0)
        mask_3d = make_mask_3d(mask, ds_nemo)
        dV = ds_nemo[area_name(ds_nemo)]*ds_nemo[dz_name(ds_nemo)]*mask_3d*mask_depth
        data = (ds_nemo[nemo_var]*dV).sum(dim=[x_name, y_name,'deptht'])/dV.sum(dim=[x_name, y_name,'deptht'])
    elif option == 'at_tmax':
        mask_3d = make_mask_3d(mask, ds_nemo)
        # Find maximum temperature below z_shallow at the given point
        # First find the nearest grid cell to that point
        [j,i] = closest_point(ds_nemo, [lon0, lat0])
        try:
            temp_column = ds_nemo['thetao'].isel({x_name:i, y_name:j})
        except(KeyError):
            temp_column = ds_nemo['thetao_con'].isel({x_name:i, y_name:j})
        # Get depth index of the maximum below z_shallow, neglecting land mask (identically zero)
        k = temp_column.where((mask_3d != 0)*(ds_nemo['deptht'] > z_shallow)).argmax(dim='deptht')
        # Now extract variable at this column
        if nemo_var == 'deptht':
            data_column = ds_nemo[nemo_var]
        elif nemo_var in ['thetao', 'thetao_con']:
            data_column = temp_column
        else:
            data_column = ds_nemo[nemo_var].isel({x_name:i, y_name:j})
        data = data_column.isel(deptht=k)
    elif option == 'transport':
        # Calculate zonal or meridional transport
        data = transport(ds_nemo, lon0=lon0, lat0=lat0, lon_bounds=lon_bounds, lat_bounds=lat_bounds)
    elif option == 'gyre_transport':
        ds_domcfg = xr.open_dataset(domain_cfg, decode_times=time_coder).squeeze()
        if ds_nemo.sizes[y_name] < ds_domcfg.sizes[y_name]:
            # The NEMO dataset was trimmed (eg by MOOSE for UKESM) to the southernmost latitudes. Do the same for domain_cfg.
            ds_domcfg = ds_domcfg.isel({y_name:slice(0, ds_nemo.sizes[y_name])})
        if halo:
            ds_domcfg = ds_domcfg.isel({x_name:slice(1,-1)})
        data = gyre_transport(region, ds_nemo, ds_nemo, ds_domcfg, periodic=periodic, halo=halo)
    elif option == 'max':
        data = ds_nemo[nemo_var].max(dim=[x_name,y_name])
       
    data *= factor
    data = data.assign_attrs(long_name=title, units=units)

    return data, ds_nemo


# As above, but for PP output files from the UM atmosphere. 
def calc_timeseries_um (var, file_path):

    import iris
    import warnings
    import cftime

    # Parse variable name
    if var == 'global_mean_sat':
        option = 'area_avg'
        um_var = 'air_temperature'
        units = 'K'
        title = 'Global mean near-surface air temperature'

    # Read the correct variable from the file
    # Suppress warnings (year_zero kwarg ignored for idealised calendars)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        cube = iris.load_cube(file_path, um_var) 

    if option == 'area_avg':
        # Following code by Jane Mulcahy and Catherine Hardacre
        if cube.coord('latitude').bounds is None:
            cube.coord('latitude').guess_bounds()
        if cube.coord('longitude').bounds is None:
            cube.coord('longitude').guess_bounds()
        grid_areas = iris.analysis.cartography.area_weights(cube)
        data_iris = cube.collapsed(['longitude', 'latitude'], iris.analysis.MEAN, weights=grid_areas)

    # Now convert to a DataArray and get the time dimension to match NEMO conventions
    data = xr.DataArray([float(data_iris.data)], coords={'time_counter':[0.]})
    data = data.assign_coords(time_centered=('time_counter', cftime.num2date(cube.coord('time').points, cube.coord('time').units.name, calendar=cube.coord('time').units.calendar)))
    data.load()

    return data


# Helper function to overwrite file
# Make a temporary file and then rename it to the old file. This is safer than doing it in one line with .to_netcdf, because if that returns an error the original file will be deleted and data will be lost.
def overwrite_file (ds_new, timeseries_file, unlimited_dims='time_centered'):
    timeseries_file_tmp = timeseries_file.replace('.nc', '_tmp.nc')
    ds_new.to_netcdf(timeseries_file_tmp, mode='w', unlimited_dims=unlimited_dims)
    os.rename(timeseries_file_tmp, timeseries_file)
    ds_new.close()


# Precompute the given list of timeseries from the given xarray Dataset of NEMO output (or PP file if pp=True). Save in a NetCDF file which concatenates after each call to the function.
def precompute_timeseries (ds_nemo, timeseries_types, timeseries_file, halo=True, periodic=True, 
                           domain_cfg='/gws/ssde/j25b/terrafirma/kaight/input_data/grids/domcfg_eORCA1v2.2x.nc',
                           name_remapping='', nemo_mesh='', pp=False):

    x_name, y_name = xy_name(ds_nemo)
    if halo and not pp:
        # Remove the halo
        ds_nemo = ds_nemo.isel({x_name:slice(1,-1)})

    # Calculate each timeseries and save to a Dataset
    ds_new = None
    for var in timeseries_types:
        #print('...'+var)
        if pp:
            data = calc_timeseries_um(var, ds_nemo)
        else:
            try:
                data, ds_nemo = calc_timeseries(var, ds_nemo, domain_cfg=domain_cfg, halo=halo, periodic=periodic, name_remapping=name_remapping, nemo_mesh=nemo_mesh)
            except(KeyError):
                # Incomplete dataset missing some crucial variables. This can happen when grid-T is present but isf-T is missing, or vice versa. Return a masked value.
                print('Warning: missing variables')
                data = ds_nemo['time_counter'].where(False)
        if ds_new is None:            
            ds_new = xr.Dataset({var:data})
        else:
            ds_new = ds_new.assign({var:data})
    # Use time_centered as the dimension as it includes real times - time_counter is reset to 0 every output file
    ds_new = ds_new.swap_dims({'time_counter':'time_centered'})
    if pp:
        ds_new = ds_new.drop_vars({'time_counter'})

    if os.path.isfile(timeseries_file):
        # File already exists; read it
        ds_old = xr.open_dataset(timeseries_file, decode_times=time_coder)
        if 'forecast_period' in ds_old:
            # Old formulation using conversion from Iris (breaks in 2300s with datetime overflow): drop unused coordinates
            ds_old = ds_old.drop_vars(['forecast_period', 'forecast_reference_time', 'height', 'latitude', 'longitude'])
        # Concatenate new data
        ds_new.load()
        ds_new = xr.concat([ds_old, ds_new], dim='time_centered')
        ds_old.close()

    # Save to file
    overwrite_file(ds_new, timeseries_file)


# Like precompute_timeseries, but for Hovmollers (area-averaged over given region, retain the depth dimension).
# hovmoller_types is a list with encoding <region>_<var>, eg dotson_cosgrove_shelf_temp. Currently only temp and salt are supported.
def precompute_hovmollers (ds_nemo, hovmoller_types, hovmoller_file, halo=False):

    var_names = ['temp', 'salt']
    nemo_vars = ['thetao', 'so']
    titles = ['Temperature', 'Salinity']
    units = [deg_string+'C', gkg_string]

    x_name, y_name = xy_name(ds_nemo)
    if halo:
        ds_nemo = ds_nemo.isel({x_name:slice(1,-1)})
    if 'thetao' not in ds_nemo and 'thetao_con' in ds_nemo:
        # UKESM2 naming convention
        nemo_vars = ['thetao_con', 'so_abs']

    # Decode hovmoller_types
    regions = []
    for ht in hovmoller_types:
        found = False
        for var in var_names:
            if var in ht:
                found = True
                region = ht[:ht.index('_'+var)]
                if region not in regions:
                    regions.append(region)
                break
        if not found:
            raise Exception('Invalid variable '+ht)
    
    ds_new = None
    for region in regions:
        # Get 2D mask
        if region.endswith('cavity'):
            region0 = region[:region.index('_cavity')]
            region_type = 'cavity'
        elif 'shelf' in region:
            region0 = region[:region.index('_shelf')]
            region_type = 'shelf'
        else:
            region0 = region
            region_type = 'all'
        if region0 in region_points and region_type == 'cavity':
            mask, ds_nemo, region_name = single_cavity_mask(region0, ds_nemo, return_name=True)
        else:
            mask, ds_nemo, region_name = region_mask(region0, ds_nemo, option=region_type, return_name=True)
        # Extend to 3D with depth-dependent land mask applied
        mask_3d = make_mask_3d(mask, ds_nemo)
        # Prepare area integrand in 3D
        dA_3d = xr.broadcast(ds_nemo[area_name(ds_nemo)], mask_3d)[0]*mask_3d
        # Now loop over NEMO variables
        for v in range(len(var_names)):
            var_full = region+'_'+var_names[v]
            if var_full not in hovmoller_types:
                continue
            data = (ds_nemo[nemo_vars[v]]*dA_3d).sum(dim=[x_name, y_name])/dA_3d.sum(dim=[x_name, y_name])
            data = data.assign_attrs(long_name=titles[v]+' for '+region_name, units=units[v])
            # Add to dataset
            if ds_new is None:
                ds_new = xr.Dataset({var_full:data})
            else:
                ds_new = ds_new.assign({var_full:data})
    # Use time_centered as the dimension
    ds_new = ds_new.swap_dims({'time_counter':'time_centered'})

    if os.path.isfile(hovmoller_file):
        # Concatenate with existing data
        ds_old = xr.open_dataset(hovmoller_file, decode_times=time_coder)
        ds_new.load()
        ds_new = xr.concat([ds_old, ds_new], dim='time_centered')
        ds_old.close()

    overwrite_file(ds_new, hovmoller_file)
    

# Precompute timeseries from the given simulation, either from the beginning (timeseries_file does not exist) or picking up where it left off (timeseries_file does exist). Considers all NEMO output files stamped with suite_id in the given directory sim_dir on the given grid (gtype='T', 'U', 'icemod' etc), and assumes the timeseries file is in that directory too (unless timeseries_dir is set).
# If hovmoller=True, will precompute Hovmoller variables with preserved depth dimension (see precompute_hovmollers above)
# If convert_teos10=True, will convert from EOS-80 to TEOS-10.
def update_simulation_timeseries (suite_id, timeseries_types, timeseries_file='timeseries.nc', timeseries_dir=None, config='', 
                                  sim_dir='./', freq='m', halo=True, periodic=True, gtype='T', name_remapping='', nemo_mesh='',
                                  domain_cfg='/gws/ssde/j25b/terrafirma/kaight/input_data/grids/domcfg_eORCA1v2.2x.nc', compressed=False, hovmoller=False, convert_teos10=False):
    import re
    from datetime import datetime
    import gsw

    if timeseries_dir is None:
        timeseries_dir = sim_dir
    update = os.path.isfile(timeseries_dir+timeseries_file)
    if update:
        # Timeseries file already exists
        # Get last time index
        ds_ts = xr.open_dataset(timeseries_dir+timeseries_file, decode_times=time_coder)
        time_last  = ds_ts['time_centered'][-1].dt
        year_last  = time_last.year
        month_last = time_last.month
        ds_ts.close()

    # Identify NEMO output files in the given directory, constructed as wildcard strings for each date code
    nemo_files = []
    if config=='eANT025':
        if compressed:
            file_tail = f'_{gtype}_compressed.nc'
        else:
            file_tail = f'_{gtype}.nc'
    else:
        file_tail = f'-{gtype}.nc'
        
    for f in os.listdir(sim_dir):
        if os.path.isdir(f'{sim_dir}/{f}'): continue # skip directories
        if not f.endswith(file_tail): continue    # Not a NEMO output file on this grid; skip it

        if config=='eANT025':
            if f.startswith(f'{config}.{suite_id}_1{freq}_'):
                # file naming conventions
                file_head = f'{config}.{suite_id}_1{freq}_' 
            else:
                # Something else; skip it
                continue
        else:
            if f.startswith('nemo_'+suite_id+'o_1'+freq+'_'):
                # UKESM file naming conventions
                file_head = 'nemo_'+suite_id+'o_1'+freq+'_'
            elif f.startswith(suite_id+'_1'+freq+'_'):
                # Standalone NEMO file naming conventions
                file_head = suite_id+'_1'+freq+'_'
            else:
                # Something else; skip it
                continue
        # Extract date code    
        date_code  =  re.findall(r'\d{4}\d{2}\d{2}', f) # find parts of filename that look like a date, typically two dates in NEMO
        file_dates = []
        for d in date_code:
            file_date = datetime.strptime(d, '%Y%m%d').date()
            file_dates.append(file_date) # list containing dates in the filename
        if update:
            # Need to check if date code has already been processed
            year = file_dates[0].year
            month = file_dates[0].month
            if year < year_last or (year==year_last and month<=month_last):
                # Skip it
                continue
        # Now construct wildcard string and add to list if it's not already there
        file_pattern = f'{file_head}{date_code[0]}?{date_code[1]}*{file_tail}'
        if file_pattern not in nemo_files:
            nemo_files.append(file_pattern)
    if len(nemo_files) == 0 and not update:
        raise Exception('No valid files found. Check if suite_id='+suite_id+' is correct.')
    # Now sort alphabetically - i.e. by ascending date code
    nemo_files.sort()

    # Loop through each date code and process
    for file_pattern in nemo_files:
        print('Processing '+file_pattern)
        '''has_isfT = os.path.isfile(f"{sim_dir}/{file_pattern.replace('*','_isf')}")
        has_gridT = os.path.isfile(f"{sim_dir}/{file_pattern.replace('*','_grid')}")
        if sum([has_isfT, has_gridT]) == 1:
            if has_isfT and not has_gridT:
                print('Warning: isf-T file exists with no matching grid-T file.')
            else:
                print('Warning: grid-T file exists with no matching isf-T file.')
            if file_pattern == nemo_files[-1]:
                print('This is the last file, so it will probably be pulled from MASS later. Stopping.')
                break
            else:
                print('Timeseries file will have some NaNs at this index.')'''

        dsV = None
        ds_SBC = None
        if 'weddell_gyre_transport' in timeseries_types or 'ross_gyre_transport' in timeseries_types: # need to load both gridU and grid V files to be able to calculate this; not currently the neatest approach
            if gtype not in ['U', 'V']:
                raise Exception('Grid type must be specified as either U or V when calculating gyre transport') # should be U and V:
            ds_nemo = xr.open_dataset(glob.glob(f'{sim_dir}/{file_pattern}'.replace('V.nc', 'U.nc'))[0], decode_times=time_coder)
            ds_nemo = ds_nemo[[dz_name(ds_nemo, gtype='U'),'uo']].rename({'nav_lon':'nav_lon_grid_U','nav_lat':'nav_lat_grid_U'})
            if dz_name(ds_nemo, gtype='U') == 'thkcello':
                ds_nemo = ds_nemo.rename({'thkcello':'thkcelluo'})
            dsV = xr.open_dataset(glob.glob(f'{sim_dir}/{file_pattern}'.replace('U.nc', 'V.nc'))[0], decode_times=time_coder)
            dsV = dsV[[dz_name(dsV, gtype='V'),'vo']].rename({'nav_lon':'nav_lon_grid_V','nav_lat':'nav_lat_grid_V'})
            if dz_name(dsV, gtype='V') == 'thkcello':
                dsV = dsV.rename({'thkcello':'thkcellvo'})
        else:
            ds_nemo = xr.open_mfdataset(f'{sim_dir}/{file_pattern}', decode_times=time_coder)
            if gtype == 'T':
                # Add SBC file to the dataset if it exists
                try:
                    ds_SBC = xr.open_mfdataset(f'{sim_dir}/{file_pattern}'.replace('_T', '_SBC'), decode_times=time_coder)
                except(OSError):
                    pass
        # Loop over time indices to save memory
        # Fastest option is to load datasets after slicing but before merging
        num_t = ds_nemo.sizes['time_counter']
        for t in range(num_t):
            if num_t > 1:
                print('...month '+str(t+1))
            # Sneaky selection of slice of size 1, to prevent dimension collapsing
            ds_tmp = ds_nemo.isel(time_counter=slice(t,t+1))
            ds_tmp.load()
            if dsV is not None:
                dsV_tmp = dsV.isel(time_counter=slice(t,t+1))
                dsV_tmp.load()
                ds_tmp = ds_tmp.merge(dsV_tmp)
            if ds_SBC is not None:
                ds_SBC_tmp = ds_SBC.isel(time_counter=slice(t,t+1))
                ds_SBC_tmp.load()
                ds_tmp = ds_tmp.merge(ds_SBC_tmp)
            if convert_teos10 and any(var in ds_tmp for var in ['thetao', 'tob', 'so', 'sob']):
                # Convert from EOS-80 to TEOS-10
                depth_3d = xr.broadcast(ds_tmp['deptht'], ds_tmp['so'])[0].where(ds_tmp['so']!=0)
                depth_bottom = depth_3d.max(dim='deptht')
                lon_name, lat_name = latlon_name(ds_tmp)
                for temp_var, salt_var, depth in zip(['thetao', 'tob'], ['so', 'sob'], [depth_3d, depth_bottom]):
                    if temp_var in ds_tmp:
                        abs_salt = gsw.SA_from_SP(ds_tmp[salt_var], depth, ds_tmp[lon_name], ds_tmp[lat_name])
                        con_temp = gsw.CT_from_pt(abs_salt, ds_tmp[temp_var])
                        ds_tmp[temp_var] = con_temp
                        ds_tmp[salt_var] = abs_salt
            if hovmoller:
                precompute_hovmollers(ds_tmp, timeseries_types, f'{timeseries_dir}/{timeseries_file}', halo=halo)
            else:
                precompute_timeseries(ds_tmp, timeseries_types, f'{timeseries_dir}/{timeseries_file}', halo=halo, periodic=periodic, domain_cfg=domain_cfg, name_remapping=name_remapping, nemo_mesh=nemo_mesh)
        ds_nemo.close()


# As above, but for PP output files from the UM atmosphere. 
def update_simulation_timeseries_um (suite_id, timeseries_types, timeseries_file='timeseries_um.nc', sim_dir='./', stream='p5'):

    update = os.path.isfile(sim_dir+timeseries_file)
    if update:
        # Timeseries file already exists
        # Get last time index
        ds_ts = xr.open_dataset(sim_dir+timeseries_file, decode_times=time_coder)
        time_last = ds_ts['time_centered'].data[-1]
        year_last = time_last.year
        month_last = time_last.month
        ds_ts.close()

    # Identify all the PP files for the given stream
    date_codes = []
    file_head = suite_id+'a.'+stream
    file_tail = '.pp'
    for f in os.listdir(sim_dir):
        if os.path.isdir(sim_dir+'/'+f):
            # Skip directories
            continue
        if not (f.startswith(file_head)) or not (f.endswith(file_tail)):
            # Not a UM output file for this stream
            continue
        # Extract date code (yyyymmm)
        date_code = f[len(file_head):len(file_head)+7]
        # Replace mmm abbreviation (eg jan) with numbers (eg 01) so we can sort and compare
        date_code = date_code[:4] + month_convert(date_code[4:])
        if update:
            # Need to check if date code has already been processed
            year = int(date_code[:4])
            month = int(date_code[4:6])
            if year < year_last or (year==year_last and month<=month_last):
                # Skip it
                continue
        date_codes.append(date_code)
    # Now sort alphabetically - i.e. by ascending date code
    date_codes.sort()
    
    # Loop through each date code, reconstruct the filename, and process
    for date_code in date_codes:
        fname = sim_dir + '/' + file_head + date_code[:4] + month_convert(date_code[4:]) + file_tail
        print('Processing '+fname)
        precompute_timeseries(fname, timeseries_types, sim_dir+'/'+timeseries_file, pp=True)
        
def calc_hovmoeller_region(var, region,
                           run_folder='/gws/ssde/j25b/anthrofail/birgal/NEMO_AIS/output/reference-4.2.2/',
                           nemo_mesh='/gws/ssde/j25b/anthrofail/birgal/NEMO_AIS/bathymetry/mesh_mask-20260121.nc'):
    
    # Load gridT files into dataset:
    gridT_files = glob.glob(f'{run_folder}*grid_T*')
    nemo_ds     = xr.open_mfdataset(gridT_files, decode_times=time_coder).isel(x_grid_T=region['x'], y_grid_T=region['y']) # load all the gridT files in the run folder

    nemo_mesh_ds     = xr.open_dataset(f'{nemo_mesh}', decode_times=time_coder)
    nemo_mesh_subset = nemo_mesh_ds.rename({'x':'x_grid_T','y':'y_grid_T','nav_lev':'deptht'}).isel(x_grid_T=region['x'], y_grid_T=region['y'], time_counter=0)
    
    var_ocean  = xr.where(nemo_mesh_subset.tmask==0, np.nan, nemo_ds[var]) 
    area_ocean = xr.where(nemo_mesh_subset.tmask==0, np.nan, nemo_ds['area_grid_T']) 
    region_var = (var_ocean*area_ocean).sum(dim=['x_grid_T','y_grid_T'])/(area_ocean.sum(dim=['x_grid_T','y_grid_T']))

    return region_var


# Check the given timeseries file for missing months (this can happen sometimes when files are missing in MASS). Fill the missing months with NaN.
def fix_missing_months (timeseries_file):

    import cftime

    ds = xr.open_dataset(timeseries_file, decode_times=time_coder)
    t_start = 0
    while True:
        time = ds['time_centered']
        for t in range(t_start, time.size-1):
            # Check if the next time index is 1 month ahead
            year_next, month_next = add_months(time[t].dt.year, time[t].dt.month, 1)
            if year_next != time[t+1].dt.year or month_next != time[t+1].dt.month:
                print('Missing data at '+str(year_next.data)+'-'+str(month_next.data).zfill(2))
                # Create a new time index with NaN data
                # First check data type - can't find a cleaner way to do this
                if isinstance(time[t].data.item(), cftime.Datetime360Day):
                    new_time = cftime.Datetime360Day(year=year_next, month=month_next, day=time[t].dt.day)
                else:
                    raise Exception('Time index uses data type '+type(time[t].data.item())+'; need to add this case to fix_missing_months()')
                ds_tmp = ds.isel(time_centered=t).where(False).copy(deep=True)
                ds_tmp.coords['time_centered'] = [new_time]                
                # Splice into existing data
                ds = xr.concat([ds.isel(time_centered=slice(0,t+1)), ds_tmp, ds.isel(time_centered=slice(t+1,None))], dim='time_centered')
                # Now start a new loop with the larger array, from where we left off
                t_start = t
                break
            if t == time.size-2:
                # Got to the end successfully; set a flag
                t_start = -1
        if t_start == -1:
            # All done
            break
    overwrite_file(ds, timeseries_file)


# Check the given timeseries for big chunks of NaNs (3 or more in a row), which could indicate a chunk of missing files on MASS. Check only the given variables (typically one per file type used to generate the timeseries, eg one from grid-T and one from isf-T).
def check_nans (timeseries_file, var_names=['all_massloss', 'all_bwtemp']):

    limit = 3

    ds = xr.open_dataset(timeseries_file, decode_times=time_coder)
    for var in var_names:
        if np.count_nonzero(ds[var].isnull()):
            # There are some NaNs; check for consecutive ones
            count = 0
            max_count = 0
            for t in range(ds.sizes['time_centered']):
                if ds[var].isel(time_centered=t).isnull():
                    print('Missing data at '+str(ds['time_centered'][t].dt.year.item())+'-'+str(ds['time_centered'][t].dt.month.item()))
                    count += 1
                    max_count = max(count, max_count)
                else:
                    count = 0
            if max_count >= limit:
                print('Problem with '+timeseries_file+': '+str(np.count_nonzero(ds[var].isnull()))+' NaNs, max block '+str(max_count))
                break
                    
            

    
            
        
    
                                

    
        
        
