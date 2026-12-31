"""
STEP 2: PRE-PROCESS DATA
=========================
Variable-specific preprocessing:
  - 10ff: wind speed from the u/v components
  - 2t: lapse-rate correction to the station height
  - tp24: 24 h accumulation
This step reads the options; the calculations are made during the extraction and the loading.
"""
from utils import physical_variable as _physical_variable


def run_step2(config, paths):
    """
    Execute Step 2: Pre-process Data
    Returns preprocessing settings to use in extraction
    """
    print("\n" + "="*80)
    print("STEP 2: PRE-PROCESS DATA")
    print("="*80)
    
    variable = config['variable']
    cfg = config.get('preprocess') or {}
    
    print(f"\nVariable: {variable}")
    
    preprocess_settings = {}
    
    if _physical_variable(variable) == '2t':
        apply_correction = cfg.get('lapse_rate_correction', True)
        lapse_rate = cfg.get('lapse_rate', -0.0065)
        if apply_correction:
            print(f"  → Lapse-rate correction will be applied: {lapse_rate} K/m")
        else:
            print(f"  → Lapse-rate correction DISABLED (lapse_rate_correction: false)")
        preprocess_settings['lapse_rate_correction'] = apply_correction
        preprocess_settings['lapse_rate'] = lapse_rate
    
    elif _physical_variable(variable) == '10ff':
        print("  → Wind speed is calculated from 10u and 10v at the stations")

    elif variable == 'tp24':
        period = cfg.get('precipitation_accumulation_hours', 24)
        if period != 24:
            raise ValueError(f"preprocess.precipitation_accumulation_hours is {period}: tp24 is a 24 h total")
        print("  → 24 h totals from the difference between two steps")

    print("\n✓ Step 2 complete")
    
    return preprocess_settings
