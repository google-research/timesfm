from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import timesfm
# 0. Declare forecasting constants.
#dataset = "root_homec_weather_HomeC"
#measurements = "Use_KW", "Gen_KW", "Houseoverall_KW", "Dishwasher_KW", "Furnace1_KW", "Furnace2_KW", "Homeoffice_KW", "Fridge_KW", "Winecellar_KW", "Garagedoor_KW", "Kitchen12_KW", "Kitchen14_KW", "Kitchen38_KW", "Barn_KW", "Well_KW", "Microwave_KW", "Livingroom_KW", "Solar_KW", "Temperature", "Humidity", "Visibility", "ApparentTemperature", "Pressure", "WindSpeed", "CloudCover", "WindBearing", "PrecipIntensity", "DewPoint", "PrecipProbability"
#dataset = "root_opsd_household_60min_singleindex"  # 15 or 60
#measurements = "cet_cest_timestamp", "DE_KN_industrial1_grid_import", "DE_KN_industrial1_pv_1", "DE_KN_industrial1_pv_2", "DE_KN_industrial2_grid_import", "DE_KN_industrial2_pv", "DE_KN_industrial2_storage_charge", "DE_KN_industrial2_storage_decharge", "DE_KN_industrial3_area_offices", "DE_KN_industrial3_area_room_1", "DE_KN_industrial3_area_room_2", "DE_KN_industrial3_area_room_3", "DE_KN_industrial3_area_room_4", "DE_KN_industrial3_compressor", "DE_KN_industrial3_cooling_aggregate", "DE_KN_industrial3_cooling_pumps", "DE_KN_industrial3_dishwasher", "DE_KN_industrial3_ev", "DE_KN_industrial3_grid_import", "DE_KN_industrial3_machine_1", "DE_KN_industrial3_machine_2", "DE_KN_industrial3_machine_3", "DE_KN_industrial3_machine_4", "DE_KN_industrial3_machine_5", "DE_KN_industrial3_pv_facade", "DE_KN_industrial3_pv_roof", "DE_KN_industrial3_refrigerator", "DE_KN_industrial3_ventilation", "DE_KN_public1_grid_import", "DE_KN_public2_grid_import", "DE_KN_residential1_dishwasher", "DE_KN_residential1_freezer", "DE_KN_residential1_grid_import", "DE_KN_residential1_heat_pump", "DE_KN_residential1_pv", "DE_KN_residential1_washing_machine", "DE_KN_residential2_circulation_pump", "DE_KN_residential2_dishwasher", "DE_KN_residential2_freezer", "DE_KN_residential2_grid_import", "DE_KN_residential2_washing_machine", "DE_KN_residential3_circulation_pump", "DE_KN_residential3_dishwasher", "DE_KN_residential3_freezer", "DE_KN_residential3_grid_export", "DE_KN_residential3_grid_import", "DE_KN_residential3_pv", "DE_KN_residential3_refrigerator", "DE_KN_residential3_washing_machine", "DE_KN_residential4_dishwasher", "DE_KN_residential4_ev", "DE_KN_residential4_freezer", "DE_KN_residential4_grid_export", "DE_KN_residential4_grid_import", "DE_KN_residential4_heat_pump", "DE_KN_residential4_pv", "DE_KN_residential4_refrigerator", "DE_KN_residential4_washing_machine", "DE_KN_residential5_dishwasher", "DE_KN_residential5_grid_import", "DE_KN_residential5_refrigerator", "DE_KN_residential5_washing_machine", "DE_KN_residential6_circulation_pump", "DE_KN_residential6_dishwasher", "DE_KN_residential6_freezer", "DE_KN_residential6_grid_export", "DE_KN_residential6_grid_import", "DE_KN_residential6_pv", "DE_KN_residential6_washing_machine"
#dataset = "root_opsd_household_1min_singleindex"
#measurements = "cet_cest_timestamp","DE_KN_industrial1_grid_import","DE_KN_industrial1_pv_1","DE_KN_industrial1_pv_2","DE_KN_industrial2_grid_import","DE_KN_industrial2_pv","DE_KN_industrial2_storage_charge","DE_KN_industrial2_storage_decharge","DE_KN_industrial3_area_offices","DE_KN_industrial3_area_room_1","DE_KN_industrial3_area_room_2","DE_KN_industrial3_area_room_3","DE_KN_industrial3_area_room_4","DE_KN_industrial3_compressor","DE_KN_industrial3_cooling_aggregate","DE_KN_industrial3_cooling_pumps","DE_KN_industrial3_dishwasher","DE_KN_industrial3_ev","DE_KN_industrial3_grid_import","DE_KN_industrial3_machine_1","DE_KN_industrial3_machine_2","DE_KN_industrial3_machine_3","DE_KN_industrial3_machine_4","DE_KN_industrial3_machine_5","DE_KN_industrial3_pv_facade","DE_KN_industrial3_pv_roof","DE_KN_industrial3_refrigerator","DE_KN_industrial3_ventilation","DE_KN_public1_grid_import","DE_KN_public2_grid_import","DE_KN_residential1_dishwasher","DE_KN_residential1_freezer","DE_KN_residential1_grid_import","DE_KN_residential1_heat_pump","DE_KN_residential1_pv","DE_KN_residential1_washing_machine","DE_KN_residential2_circulation_pump","DE_KN_residential2_dishwasher","DE_KN_residential2_freezer","DE_KN_residential2_grid_import","DE_KN_residential2_washing_machine","DE_KN_residential3_circulation_pump","DE_KN_residential3_dishwasher","DE_KN_residential3_freezer","DE_KN_residential3_grid_export","DE_KN_residential3_grid_import","DE_KN_residential3_pv","DE_KN_residential3_refrigerator","DE_KN_residential3_washing_machine","DE_KN_residential4_dishwasher","DE_KN_residential4_ev","DE_KN_residential4_freezer","DE_KN_residential4_grid_export","DE_KN_residential4_grid_import","DE_KN_residential4_heat_pump","DE_KN_residential4_pv","DE_KN_residential4_refrigerator","DE_KN_residential4_washing_machine","DE_KN_residential5_dishwasher","DE_KN_residential5_grid_import","DE_KN_residential5_refrigerator","DE_KN_residential5_washing_machine","DE_KN_residential6_circulation_pump","DE_KN_residential6_dishwasher","DE_KN_residential6_freezer","DE_KN_residential6_grid_export","DE_KN_residential6_grid_import","DE_KN_residential6_pv","DE_KN_residential6_washing_machine"
#dataset = "root_opsd_timeseries_opsd_time_series_15min"
#measurements = "cet_cest_timestamp","AT_load_actual_entsoe_transparency","AT_load_forecast_entsoe_transparency","AT_price_day_ahead","AT_solar_generation_actual","AT_wind_onshore_generation_actual","BE_load_actual_entsoe_transparency","BE_load_forecast_entsoe_transparency","DE_load_actual_entsoe_transparency","DE_load_forecast_entsoe_transparency","DE_solar_capacity","DE_solar_generation_actual","DE_solar_profile","DE_wind_capacity","DE_wind_generation_actual","DE_wind_profile","DE_wind_offshore_capacity","DE_wind_offshore_generation_actual","DE_wind_offshore_profile","DE_wind_onshore_capacity","DE_wind_onshore_generation_actual","DE_wind_onshore_profile","DE_50hertz_load_actual_entsoe_transparency","DE_50hertz_load_forecast_entsoe_transparency","DE_50hertz_solar_generation_actual","DE_50hertz_wind_generation_actual","DE_50hertz_wind_offshore_generation_actual","DE_50hertz_wind_onshore_generation_actual","DE_LU_load_actual_entsoe_transparency","DE_LU_load_forecast_entsoe_transparency","DE_LU_solar_generation_actual","DE_LU_wind_generation_actual","DE_LU_wind_offshore_generation_actual","DE_LU_wind_onshore_generation_actual","DE_amprion_load_actual_entsoe_transparency","DE_amprion_load_forecast_entsoe_transparency","DE_amprion_solar_generation_actual","DE_amprion_wind_onshore_generation_actual","DE_tennet_load_actual_entsoe_transparency","DE_tennet_load_forecast_entsoe_transparency","DE_tennet_solar_generation_actual","DE_tennet_wind_generation_actual","DE_tennet_wind_offshore_generation_actual","DE_tennet_wind_onshore_generation_actual","DE_transnetbw_load_actual_entsoe_transparency","DE_transnetbw_load_forecast_entsoe_transparency","DE_transnetbw_solar_generation_actual","DE_transnetbw_wind_onshore_generation_actual","HU_load_actual_entsoe_transparency","HU_load_forecast_entsoe_transparency","HU_solar_generation_actual","HU_wind_onshore_generation_actual","LU_load_actual_entsoe_transparency","LU_load_forecast_entsoe_transparency","NL_load_actual_entsoe_transparency","NL_load_forecast_entsoe_transparency","NL_solar_generation_actual","NL_wind_generation_actual","NL_wind_offshore_generation_actual","NL_wind_onshore_generation_actual"
#dataset = "root_opsd_timeseries_opsd_time_series_30min"
#measurements = "cet_cest_timestamp","CY_load_actual_entsoe_transparency","CY_load_forecast_entsoe_transparency","CY_wind_onshore_generation_actual","GB_GBN_load_actual_entsoe_transparency","GB_GBN_load_forecast_entsoe_transparency","GB_GBN_solar_capacity","GB_GBN_solar_generation_actual","GB_GBN_solar_profile","GB_GBN_wind_capacity","GB_GBN_wind_generation_actual","GB_GBN_wind_profile","GB_GBN_wind_offshore_capacity","GB_GBN_wind_offshore_generation_actual","GB_GBN_wind_offshore_profile","GB_GBN_wind_onshore_capacity","GB_GBN_wind_onshore_generation_actual","GB_GBN_wind_onshore_profile","GB_NIR_load_actual_entsoe_transparency","GB_NIR_load_forecast_entsoe_transparency","GB_NIR_solar_capacity","GB_NIR_wind_onshore_capacity","GB_NIR_wind_onshore_generation_actual","GB_UKM_load_actual_entsoe_transparency","GB_UKM_load_forecast_entsoe_transparency","GB_UKM_solar_capacity","GB_UKM_solar_generation_actual","GB_UKM_wind_capacity","GB_UKM_wind_generation_actual","GB_UKM_wind_offshore_capacity","GB_UKM_wind_offshore_generation_actual","GB_UKM_wind_onshore_capacity","GB_UKM_wind_onshore_generation_actual","IE_load_actual_entsoe_transparency","IE_load_forecast_entsoe_transparency","IE_wind_onshore_generation_actual","IE_sem_load_actual_entsoe_transparency","IE_sem_load_forecast_entsoe_transparency","IE_sem_price_day_ahead","IE_sem_wind_onshore_generation_actual"
#dataset = "root_opsd_timeseries_opsd_time_series_60min"
#measurements = "cet_cest_timestamp","AT_load_actual_entsoe_transparency","AT_load_forecast_entsoe_transparency","AT_price_day_ahead","AT_solar_generation_actual","AT_wind_onshore_generation_actual","BE_load_actual_entsoe_transparency","BE_load_forecast_entsoe_transparency","BE_solar_generation_actual","BE_wind_generation_actual","BE_wind_offshore_generation_actual","BE_wind_onshore_generation_actual","BG_load_actual_entsoe_transparency","BG_load_forecast_entsoe_transparency","BG_solar_generation_actual","BG_wind_onshore_generation_actual","CH_load_actual_entsoe_transparency","CH_load_forecast_entsoe_transparency","CH_solar_capacity","CH_solar_generation_actual","CH_wind_onshore_capacity","CH_wind_onshore_generation_actual","CY_load_actual_entsoe_transparency","CY_load_forecast_entsoe_transparency","CY_wind_onshore_generation_actual","CZ_load_actual_entsoe_transparency","CZ_load_forecast_entsoe_transparency","CZ_solar_generation_actual","CZ_wind_onshore_generation_actual","DE_load_actual_entsoe_transparency","DE_load_forecast_entsoe_transparency","DE_solar_capacity","DE_solar_generation_actual","DE_solar_profile","DE_wind_capacity","DE_wind_generation_actual","DE_wind_profile","DE_wind_offshore_capacity","DE_wind_offshore_generation_actual","DE_wind_offshore_profile","DE_wind_onshore_capacity","DE_wind_onshore_generation_actual","DE_wind_onshore_profile","DE_50hertz_load_actual_entsoe_transparency","DE_50hertz_load_forecast_entsoe_transparency","DE_50hertz_solar_generation_actual","DE_50hertz_wind_generation_actual","DE_50hertz_wind_offshore_generation_actual","DE_50hertz_wind_onshore_generation_actual","DE_LU_load_actual_entsoe_transparency","DE_LU_load_forecast_entsoe_transparency","DE_LU_price_day_ahead","DE_LU_solar_generation_actual","DE_LU_wind_generation_actual","DE_LU_wind_offshore_generation_actual","DE_LU_wind_onshore_generation_actual","DE_amprion_load_actual_entsoe_transparency","DE_amprion_load_forecast_entsoe_transparency","DE_amprion_solar_generation_actual","DE_amprion_wind_onshore_generation_actual","DE_tennet_load_actual_entsoe_transparency","DE_tennet_load_forecast_entsoe_transparency","DE_tennet_solar_generation_actual","DE_tennet_wind_generation_actual","DE_tennet_wind_offshore_generation_actual","DE_tennet_wind_onshore_generation_actual","DE_transnetbw_load_actual_entsoe_transparency","DE_transnetbw_load_forecast_entsoe_transparency","DE_transnetbw_solar_generation_actual","DE_transnetbw_wind_onshore_generation_actual","DK_load_actual_entsoe_transparency","DK_load_forecast_entsoe_transparency","DK_solar_capacity","DK_solar_generation_actual","DK_wind_capacity","DK_wind_generation_actual","DK_wind_offshore_capacity","DK_wind_offshore_generation_actual","DK_wind_onshore_capacity","DK_wind_onshore_generation_actual","DK_1_load_actual_entsoe_transparency","DK_1_load_forecast_entsoe_transparency","DK_1_price_day_ahead","DK_1_solar_generation_actual","DK_1_wind_generation_actual","DK_1_wind_offshore_generation_actual","DK_1_wind_onshore_generation_actual","DK_2_load_actual_entsoe_transparency","DK_2_load_forecast_entsoe_transparency","DK_2_price_day_ahead","DK_2_solar_generation_actual","DK_2_wind_generation_actual","DK_2_wind_offshore_generation_actual","DK_2_wind_onshore_generation_actual","EE_load_actual_entsoe_transparency","EE_load_forecast_entsoe_transparency","EE_solar_generation_actual","EE_wind_onshore_generation_actual","ES_load_actual_entsoe_transparency","ES_load_forecast_entsoe_transparency","ES_solar_generation_actual","ES_wind_onshore_generation_actual","FI_load_actual_entsoe_transparency","FI_load_forecast_entsoe_transparency","FI_wind_onshore_generation_actual","FR_load_actual_entsoe_transparency","FR_load_forecast_entsoe_transparency","FR_solar_generation_actual","FR_wind_onshore_generation_actual","GB_GBN_load_actual_entsoe_transparency","GB_GBN_load_forecast_entsoe_transparency","GB_GBN_price_day_ahead","GB_GBN_solar_capacity","GB_GBN_solar_generation_actual","GB_GBN_solar_profile","GB_GBN_wind_capacity","GB_GBN_wind_generation_actual","GB_GBN_wind_profile","GB_GBN_wind_offshore_capacity","GB_GBN_wind_offshore_generation_actual","GB_GBN_wind_offshore_profile","GB_GBN_wind_onshore_capacity","GB_GBN_wind_onshore_generation_actual","GB_GBN_wind_onshore_profile","GB_NIR_load_actual_entsoe_transparency","GB_NIR_load_forecast_entsoe_transparency","GB_NIR_solar_capacity","GB_NIR_wind_onshore_capacity","GB_NIR_wind_onshore_generation_actual","GB_UKM_load_actual_entsoe_transparency","GB_UKM_load_forecast_entsoe_transparency","GB_UKM_solar_capacity","GB_UKM_solar_generation_actual","GB_UKM_wind_capacity","GB_UKM_wind_generation_actual","GB_UKM_wind_offshore_capacity","GB_UKM_wind_offshore_generation_actual","GB_UKM_wind_onshore_capacity","GB_UKM_wind_onshore_generation_actual","GR_load_actual_entsoe_transparency","GR_load_forecast_entsoe_transparency","GR_solar_generation_actual","GR_wind_onshore_generation_actual","HR_load_actual_entsoe_transparency","HR_load_forecast_entsoe_transparency","HR_solar_generation_actual","HR_wind_onshore_generation_actual","HU_load_actual_entsoe_transparency","HU_load_forecast_entsoe_transparency","HU_solar_generation_actual","HU_wind_onshore_generation_actual","IE_load_actual_entsoe_transparency","IE_load_forecast_entsoe_transparency","IE_wind_onshore_generation_actual","IE_sem_load_actual_entsoe_transparency","IE_sem_load_forecast_entsoe_transparency","IE_sem_price_day_ahead","IE_sem_wind_onshore_generation_actual","IT_load_actual_entsoe_transparency","IT_load_forecast_entsoe_transparency","IT_solar_generation_actual","IT_wind_onshore_generation_actual","IT_BRNN_price_day_ahead","IT_BRNN_wind_onshore_generation_actual","IT_CNOR_load_actual_entsoe_transparency","IT_CNOR_load_forecast_entsoe_transparency","IT_CNOR_price_day_ahead","IT_CNOR_solar_generation_actual","IT_CNOR_wind_onshore_generation_actual","IT_CSUD_load_actual_entsoe_transparency","IT_CSUD_load_forecast_entsoe_transparency","IT_CSUD_price_day_ahead","IT_CSUD_solar_generation_actual","IT_CSUD_wind_onshore_generation_actual","IT_FOGN_price_day_ahead","IT_FOGN_solar_generation_actual","IT_FOGN_wind_onshore_generation_actual","IT_GR_price_day_ahead","IT_NORD_load_actual_entsoe_transparency","IT_NORD_load_forecast_entsoe_transparency","IT_NORD_price_day_ahead","IT_NORD_solar_generation_actual","IT_NORD_wind_onshore_generation_actual","IT_NORD_AT_price_day_ahead","IT_NORD_CH_price_day_ahead","IT_NORD_FR_price_day_ahead","IT_NORD_SI_price_day_ahead","IT_PRGP_price_day_ahead","IT_PRGP_solar_generation_actual","IT_PRGP_wind_onshore_generation_actual","IT_ROSN_price_day_ahead","IT_ROSN_solar_generation_actual","IT_ROSN_wind_onshore_generation_actual","IT_SACO_AC_price_day_ahead","IT_SACO_DC_price_day_ahead","IT_SARD_load_actual_entsoe_transparency","IT_SARD_load_forecast_entsoe_transparency","IT_SARD_price_day_ahead","IT_SARD_solar_generation_actual","IT_SARD_wind_onshore_generation_actual","IT_SICI_load_actual_entsoe_transparency","IT_SICI_load_forecast_entsoe_transparency","IT_SICI_price_day_ahead","IT_SICI_solar_generation_actual","IT_SICI_wind_onshore_generation_actual","IT_SUD_load_actual_entsoe_transparency","IT_SUD_load_forecast_entsoe_transparency","IT_SUD_price_day_ahead","IT_SUD_solar_generation_actual","IT_SUD_wind_onshore_generation_actual","LT_load_actual_entsoe_transparency","LT_load_forecast_entsoe_transparency","LT_solar_generation_actual","LT_wind_onshore_generation_actual","LU_load_actual_entsoe_transparency","LU_load_forecast_entsoe_transparency","LV_load_actual_entsoe_transparency","LV_load_forecast_entsoe_transparency","LV_wind_onshore_generation_actual","ME_load_actual_entsoe_transparency","ME_load_forecast_entsoe_transparency","ME_wind_onshore_generation_actual","NL_load_actual_entsoe_transparency","NL_load_forecast_entsoe_transparency","NL_solar_generation_actual","NL_wind_generation_actual","NL_wind_offshore_generation_actual","NL_wind_onshore_generation_actual","NO_load_actual_entsoe_transparency","NO_load_forecast_entsoe_transparency","NO_wind_onshore_generation_actual","NO_1_load_actual_entsoe_transparency","NO_1_load_forecast_entsoe_transparency","NO_1_price_day_ahead","NO_1_wind_onshore_generation_actual","NO_2_load_actual_entsoe_transparency","NO_2_load_forecast_entsoe_transparency","NO_2_price_day_ahead","NO_2_wind_onshore_generation_actual","NO_3_load_actual_entsoe_transparency","NO_3_load_forecast_entsoe_transparency","NO_3_price_day_ahead","NO_3_wind_onshore_generation_actual","NO_4_load_actual_entsoe_transparency","NO_4_load_forecast_entsoe_transparency","NO_4_price_day_ahead","NO_4_wind_onshore_generation_actual","NO_5_load_actual_entsoe_transparency","NO_5_load_forecast_entsoe_transparency","NO_5_price_day_ahead","NO_5_wind_onshore_generation_actual","PL_load_actual_entsoe_transparency","PL_load_forecast_entsoe_transparency","PL_solar_generation_actual","PL_wind_onshore_generation_actual","PT_load_actual_entsoe_transparency","PT_load_forecast_entsoe_transparency","PT_solar_generation_actual","PT_wind_generation_actual","PT_wind_offshore_generation_actual","PT_wind_onshore_generation_actual","RO_load_actual_entsoe_transparency","RO_load_forecast_entsoe_transparency","RO_solar_generation_actual","RO_wind_onshore_generation_actual","RS_load_actual_entsoe_transparency","RS_load_forecast_entsoe_transparency","SE_load_actual_entsoe_transparency","SE_load_forecast_entsoe_transparency","SE_wind_capacity","SE_wind_offshore_capacity","SE_wind_onshore_capacity","SE_wind_onshore_generation_actual","SE_1_load_actual_entsoe_transparency","SE_1_load_forecast_entsoe_transparency","SE_1_price_day_ahead","SE_1_wind_onshore_generation_actual","SE_2_load_actual_entsoe_transparency","SE_2_load_forecast_entsoe_transparency","SE_2_price_day_ahead","SE_2_wind_onshore_generation_actual","SE_3_load_actual_entsoe_transparency","SE_3_load_forecast_entsoe_transparency","SE_3_price_day_ahead","SE_3_wind_onshore_generation_actual","SE_4_load_actual_entsoe_transparency","SE_4_load_forecast_entsoe_transparency","SE_4_price_day_ahead","SE_4_wind_onshore_generation_actual","SI_load_actual_entsoe_transparency","SI_load_forecast_entsoe_transparency","SI_solar_generation_actual","SI_wind_onshore_generation_actual","SK_load_actual_entsoe_transparency","SK_load_forecast_entsoe_transparency","SK_solar_generation_actual","SK_wind_onshore_generation_actual","UA_load_actual_entsoe_transparency","UA_load_forecast_entsoe_transparency"
#dataset = "root_toniot_synthetic-IoT_Modbus"
#measurements = "datetime","FC1_Read_Input_Register","FC2_Read_Discrete_Value","FC3_Read_Holding_Register","FC4_Read_Coil","label","type"
#dataset = "root_toniot_synthetic-IoT_Motion_Light"
#measurements = "datetime","motion_status","light_status","label","type"
#dataset = "root_toniot_synthetic-IoT_Thermostat"
#measurements = "datetime","current_temperature","thermostat_status","label","type"
#dataset = "root_toniot_synthetic-IoT_Weather"
#measurements = "datetime","temperature","pressure","humidity","label","type"

CONTEXT_LEN = 512
HORIZON = 30
PLOT_DIR = Path("forecast_plots")
DATASETS = [
    ("root_combed_iiitd-AHU_Current0",                         ("amperes",)),
    ("root_combed_iiitd-AHU_Current1",                         ("amperes",)),
    ("root_combed_iiitd-AHU_Current2",                         ("amperes",)),
    ("root_combed_iiitd-AHU_Current3",                         ("amperes",)),
    ("root_combed_iiitd-AHU_Energy0",                          ("energyuse",)),
    ("root_combed_iiitd-AHU_Energy1",                          ("energyuse",)),
    ("root_combed_iiitd-AHU_Energy2",                          ("energyuse",)),
    ("root_combed_iiitd-AHU_Energy3",                          ("energyuse",)),
    ("root_combed_iiitd-AHU_Power0",                           ("kilowatts",)),
    ("root_combed_iiitd-AHU_Power1",                           ("kilowatts",)),
    ("root_combed_iiitd-AHU_Power2",                           ("kilowatts",)),
    ("root_combed_iiitd-AHU_Power3",                           ("kilowatts",)),
    ("root_combed_iiitd-Building_Total_Mains_Current",         ("amperes",)),
    ("root_combed_iiitd-Building_Total_Mains_Energy",          ("energyuse",)),
    ("root_combed_iiitd-Building_Total_Mains_Power",           ("kilowatts",)),
    ("root_combed_iiitd-Floor_Total_Current1",                 ("amperes",)),
    ("root_combed_iiitd-Floor_Total_Current2",                 ("amperes",)),
    ("root_combed_iiitd-Floor_Total_Current3",                 ("amperes",)),
    ("root_combed_iiitd-Floor_Total_Current4",                 ("amperes",)),
    ("root_combed_iiitd-Floor_Total_Current5",                 ("amperes",)),
    ("root_combed_iiitd-Floor_Total_Energy1",                  ("energyuse",)),
    ("root_combed_iiitd-Floor_Total_Energy2",                  ("energyuse",)),
    ("root_combed_iiitd-Floor_Total_Energy3",                  ("energyuse",)),
    ("root_combed_iiitd-Floor_Total_Energy4",                  ("energyuse",)),
    ("root_combed_iiitd-Floor_Total_Energy5",                  ("energyuse",)),
    ("root_combed_iiitd-Floor_Total_Power1",                   ("kilowatts",)),
    ("root_combed_iiitd-Floor_Total_Power2",                   ("kilowatts",)),
    ("root_combed_iiitd-Floor_Total_Power3",                   ("kilowatts",)),
    ("root_combed_iiitd-Floor_Total_Power4",                   ("kilowatts",)),
    ("root_combed_iiitd-Floor_Total_Power5",                   ("kilowatts",)),
    ("root_combed_iiitd-lecture_AHU_Current0",                 ("amperes",)),
    ("root_combed_iiitd-lecture_AHU_Current1",                 ("amperes",)),
    ("root_combed_iiitd-lecture_AHU_Current2",                 ("amperes",)),
    ("root_combed_iiitd-lecture_AHU_Energy0",                  ("energyuse",)),
    ("root_combed_iiitd-lecture_AHU_Energy1",                  ("energyuse",)),
    ("root_combed_iiitd-lecture_AHU_Energy2",                  ("energyuse",)),
    ("root_combed_iiitd-lecture_AHU_Power0",                   ("kilowatts",)),
    ("root_combed_iiitd-lecture_AHU_Power1",                   ("kilowatts",)),
    ("root_combed_iiitd-lecture_AHU_Power2",                   ("kilowatts",)),
    ("root_combed_iiitd-lecture_Building_Total_Mains_Current", ("amperes",)),
    ("root_combed_iiitd-lecture_Building_Total_Mains_Energy",  ("energyuse",)),
    ("root_combed_iiitd-lecture_Building_Total_Mains_Power",   ("kilowatts",)),
    ("root_combed_iiitd-lecture_Floor_Total_Current0",         ("amperes",)),
    ("root_combed_iiitd-lecture_Floor_Total_Current1",         ("amperes",)),
    ("root_combed_iiitd-lecture_Floor_Total_Current2",         ("amperes",)),
    ("root_combed_iiitd-lecture_Floor_Total_Energy0",          ("energyuse",)),
    ("root_combed_iiitd-lecture_Floor_Total_Energy1",          ("energyuse",)),
    ("root_combed_iiitd-lecture_Floor_Total_Energy2",          ("energyuse",)),
    ("root_combed_iiitd-lecture_Floor_Total_Power0",           ("kilowatts",)),
    ("root_combed_iiitd-lecture_Floor_Total_Power1",           ("kilowatts",)),
    ("root_combed_iiitd-lecture_Floor_Total_Power2",           ("kilowatts",)),
    ("root_combed_iiitd-Lifts_Current",                        ("amperes",)),
    ("root_combed_iiitd-Lifts_Energy",                         ("energyuse",)),
    ("root_combed_iiitd-Lifts_Power",                          ("kilowatts",)),
    ("root_combed_iiitd-Light_Current",                        ("amperes",)),
    ("root_combed_iiitd-Light_Energy",                         ("energyuse",)),
    ("root_combed_iiitd-Light_Power",                          ("kilowatts",)),
    ("root_combed_iiitd-Power_Sockets_Current",                ("amperes",)),
    ("root_combed_iiitd-Power_Sockets_Energy",                 ("energyuse",)),
    ("root_combed_iiitd-Power_Sockets_Power",                  ("kilowatts",)),
    ("root_combed_iiitd-UPS_Sockets_Current",                  ("amperes",)),
    ("root_combed_iiitd-UPS_Sockets_Energy",                   ("energyuse",)),
    ("root_combed_iiitd-UPS_Sockets_Power",                    ("kilowatts",)),
]
DATASETS2 = [
    ("root_AMP_Vancouver-Electricity_B1E", ("V", "I", "f", "DPF", "APF", "P", "Pt", "Q", "Qt", "S", "St")),
    ("root_AMP_Vancouver-Electricity_B2E", ("V", "I", "f", "DPF", "APF", "P", "Pt", "Q", "Qt", "S", "St")),
    ("root_AMP_Vancouver-Electricity_BME", ("V", "I", "f", "DPF", "APF", "P", "Pt", "Q", "Qt", "S", "St")),
    ("root_AMP_Vancouver-Electricity_CDE", ("V", "I", "f", "DPF", "APF", "P", "Pt", "Q", "Qt", "S", "St")),
    ("root_AMP_Vancouver-Electricity_CWE", ("V", "I", "f", "DPF", "APF", "P", "Pt", "Q", "Qt", "S", "St")),
    ("root_AMP_Vancouver-Electricity_DNE", ("V", "I", "f", "DPF", "APF", "P", "Pt", "Q", "Qt", "S", "St")),
    ("root_AMP_Vancouver-Electricity_DWE", ("V", "I", "f", "DPF", "APF", "P", "Pt", "Q", "Qt", "S", "St")),
    ("root_AMP_Vancouver-Electricity_EBE", ("V", "I", "f", "DPF", "APF", "P", "Pt", "Q", "Qt", "S", "St")),
    ("root_AMP_Vancouver-Electricity_EQE", ("V", "I", "f", "DPF", "APF", "P", "Pt", "Q", "Qt", "S", "St")),
    ("root_AMP_Vancouver-Electricity_FGE", ("V", "I", "f", "DPF", "APF", "P", "Pt", "Q", "Qt", "S", "St")),
    ("root_AMP_Vancouver-Electricity_FRE", ("V", "I", "f", "DPF", "APF", "P", "Pt", "Q", "Qt", "S", "St")),
    ("root_AMP_Vancouver-Electricity_GRE", ("V", "I", "f", "DPF", "APF", "P", "Pt", "Q", "Qt", "S", "St")),
    ("root_AMP_Vancouver-Electricity_HPE", ("V", "I", "f", "DPF", "APF", "P", "Pt", "Q", "Qt", "S", "St")),
    ("root_AMP_Vancouver-Electricity_HTE", ("V", "I", "f", "DPF", "APF", "P", "Pt", "Q", "Qt", "S", "St")),
    ("root_AMP_Vancouver-Electricity_I",   ("WHE", "RSE", "GRE", "MHE", "B1E", "BME", "CWE", "DWE", "EQE", "FRE", "HPE", "OFE", "UTE", "WOE", "B2E", "CDE", "DNE", "EBE", "FGE", "HTE", "OUE", "TVE", "UNE")),
    ("root_AMP_Vancouver-Electricity_OFE", ("V", "I", "f", "DPF", "APF", "P", "Pt", "Q", "Qt", "S", "St")),
    ("root_AMP_Vancouver-Electricity_OUE", ("V", "I", "f", "DPF", "APF", "P", "Pt", "Q", "Qt", "S", "St")),
    ("root_AMP_Vancouver-Electricity_P",   ("WHE", "RSE", "GRE", "MHE", "B1E", "BME", "CWE", "DWE", "EQE", "FRE", "HPE", "OFE", "UTE", "WOE", "B2E", "CDE", "DNE", "EBE", "FGE", "HTE", "OUE", "TVE", "UNE")),
    ("root_AMP_Vancouver-Electricity_Q",   ("WHE", "RSE", "GRE", "MHE", "B1E", "BME", "CWE", "DWE", "EQE", "FRE", "HPE", "OFE", "UTE", "WOE", "B2E", "CDE", "DNE", "EBE", "FGE", "HTE", "OUE", "TVE", "UNE")),
    ("root_AMP_Vancouver-Electricity_RSE", ("V", "I", "f", "DPF", "APF", "P", "Pt", "Q", "Qt", "S", "St")),
    ("root_AMP_Vancouver-Electricity_S",   ("WHE", "RSE", "GRE", "MHE", "B1E", "BME", "CWE", "DWE", "EQE", "FRE", "HPE", "OFE", "UTE", "WOE", "B2E", "CDE", "DNE", "EBE", "FGE", "HTE", "OUE", "TVE", "UNE")),
    ("root_AMP_Vancouver-Electricity_TVE", ("V", "I", "f", "DPF", "APF", "P", "Pt", "Q", "Qt", "S", "St")),
    ("root_AMP_Vancouver-Electricity_UTE", ("V", "I", "f", "DPF", "APF", "P", "Pt", "Q", "Qt", "S", "St")),
    ("root_AMP_Vancouver-Electricity_WHE", ("V", "I", "f", "DPF", "APF", "P", "Pt", "Q", "Qt", "S", "St")),
    ("root_AMP_Vancouver-Electricity_WOE", ("V", "I", "f", "DPF", "APF", "P", "Pt", "Q", "Qt", "S", "St")),
    ("root_AMP_Vancouver-NaturalGas_FRG",  ("counter", "avg_rate", "inst_rate")),
    ("root_AMP_Vancouver-NaturalGas_WHG",  ("counter", "avg_rate", "inst_rate")),
    ("root_AMP_Vancouver-Water_DWW",       ("counter", "avg_rate")),
    ("root_AMP_Vancouver-Water_HTW",       ("counter", "avg_rate", "inst_rate")),
    ("root_AMP_Vancouver-Water_WHW",       ("counter", "avg_rate", "inst_rate")),
]

###################################
# 1. Load TimesFM 3.0 (downloads weights from Hugging Face on first run)
forecaster = timesfm.TimesFM3Forecaster.from_pretrained(
    "google/timesfm-3.0-pytorch",
    device="cuda",          # or "cpu"
)
PLOT_DIR.mkdir(exist_ok=True)
###################################
for dataset, measurements in DATASETS:
    # 2. Load the series
    df = pd.read_csv('/home/david/Documents/source.csv.files/DATASET-' + dataset + '.csv')  # , index_col=0
    for measurement in measurements:
        target_series = pd.to_numeric(df[measurement], errors='coerce').dropna().to_numpy(np.float32)
        context = target_series[-CONTEXT_LEN:]   # most recent 512 points
        # 3. Forecast
        out = forecaster.predict(context, horizon=HORIZON, return_quantiles=True, make_positive=True)
        median = out.forecast        # shape (30,)
        q = out.quantiles            # shape (30, 9): deciles 0.1 ... 0.9
        p10, p90 = q[:, 0], q[:, 8]
        print(f"--- {HORIZON}-step outlook for " + measurement + " ---")
        for i in range(HORIZON):
            print(f"Step {i+1}: Forecast={median[i]:.3f} (Range: {p10[i]:.3f} to {p90[i]:.3f})")
        # 4. Plot history and forecast
        history_steps = np.arange(-len(context), 0)
        forecast_steps = np.arange(HORIZON)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(history_steps, context, color="tab:blue", label="Past data")
        ax.plot(forecast_steps, median, color="tab:red", linestyle="--", marker="o", markersize=3, label="Prediction (median)")
        ax.fill_between(forecast_steps, p10, p90, color="tab:red", alpha=0.2, label="10-90% range")
        ax.axvline(0, color="black", linestyle=":", label="Start prediction")
        ax.set_title(f"TimesFM 3.0 prediction: {measurement}")
        ax.set_xlabel("step (relative to forecast start)")
        ax.set_ylabel(measurement)
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        plot_path = PLOT_DIR / f"FORECAST-{dataset}-{measurement}.png"
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        print(f"graph saved: {plot_path.resolve()}")
###################################
