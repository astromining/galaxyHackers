"""Configuration and setup script for managing paths and settings."""

import os
from pathlib import Path
from galaxy.utils import util

from dynaconf import Dynaconf


settings = Dynaconf(
    envvar_prefix="DYNACONF",
    settings_files=["settings.toml", ".secrets.toml"],
)

settings.SEED = 1  # default for reproducibility, can via changed via --seed in cli

repo_root = Path(__file__).resolve().parent.parent
workdir = Path(str(settings.WORKDIR)).expanduser()
if not workdir.is_absolute():
    workdir = (repo_root / workdir).resolve()
settings.WORKDIR = workdir

settings.STORAGE_PATH = Path(settings.WORKDIR, "storage/")
settings.METRICS_PATH = Path(settings.STORAGE_PATH, "metrics/")
settings.DATA_PATH = Path(settings.STORAGE_PATH, "data/")
settings.DESCRIPTION_PATH = Path(settings.DATA_PATH, "description/")
settings.BEST_MODELS_PATH = Path(settings.STORAGE_PATH, "best_models/")
settings.PREDICTIONS_PATH = Path(settings.STORAGE_PATH, "predictions/")

settings.MAP_ACT_PATH = Path(settings.DATA_PATH, settings.MAP_ACT_FILENAME)
settings.DR5_CLUSTERS_PATH = Path(settings.DATA_PATH, settings.DR5_CLUSTERS_FILENAME)
settings.DR6_CLUSTERS_PATH = Path(settings.DATA_PATH, settings.DR6_CLUSTERS_FILENAME)
settings.SGA_PATH = Path(settings.DATA_PATH, settings.SGA_FILENAME)
settings.SPT100_PATH = Path(settings.DATA_PATH, settings.SPT100_FILENAME)
settings.TEST_SAMPLE_PATH = Path(settings.WORKDIR, settings.TEST_SAMPLE_FILENAME)
settings.ACT_MCMF_PATH = Path(settings.DATA_PATH, settings.ACT_MCMF_FILENAME)

settings.ACT_PLACNK_DR4DR6_COADD_AA_DAYNIGHT_F090_MAP_PATH = Path(settings.DATA_PATH, settings.ACT_PLACNK_DR4DR6_COADD_AA_DAYNIGHT_F090_MAP_FILENAME)
settings.ACT_PLACNK_DR4DR6_COADD_AA_DAYNIGHT_F150_MAP_PATH = Path(settings.DATA_PATH, settings.ACT_PLACNK_DR4DR6_COADD_AA_DAYNIGHT_F150_MAP_FILENAME)
settings.ACT_PLACNK_DR6_02_COADD_AA_DAYNIGHT_F220_MAP_PATH = Path(settings.DATA_PATH, settings.ACT_PLACNK_DR6_02_COADD_AA_DAYNIGHT_F220_MAP_FILENAME)

settings.SEGMENTATION_PATH = Path(settings.STORAGE_PATH, "segmentation/")
settings.SEGMENTATION_SAMPLES_PATH = Path(settings.SEGMENTATION_PATH, "samples/")
settings.SEGMENTATION_SAMPLES_DESCRIPTION_PATH = Path(
    settings.SEGMENTATION_SAMPLES_PATH, "description/"
)
settings.SEGMENTATION_MAPS_PATH = Path(settings.SEGMENTATION_PATH, "maps/")
settings.SEGMENTATION_FULL_SKY_PATH = Path(settings.SEGMENTATION_PATH, "full_sky/")

settings.YOLO12_WEIGHTS_PATH = Path(settings.STORAGE_PATH, "yolo12_weights/")

# TODO: fix FALLBACK_URL in MAP_ACT_CONFIG and DR5_CONFIG
settings.MAP_ACT_CONFIG = {
    "RENAME_DICT": {
        "SOURCE": Path(settings.DATA_PATH, settings.MAP_ACT_ROUTE),
        "TARGET": settings.MAP_ACT_PATH,
    },
    "URL": "https://lambda.gsfc.nasa.gov/data/suborbital/ACT/ACT_dr5/maps/act_planck_dr5.01_s08s18_AA_f220_daynight_fullivar.fits",
    # "FALLBACK_URL": "https://lambda.gsfc.nasa.gov/data/suborbital/ACT/ACT_dr5/maps/act_planck_dr5.01_s08s18_AA_f220_daynight_fullivar.fits",
    "OUTPUT_PATH": str(settings.MAP_ACT_PATH),
}

settings.DR5_CONFIG = {
    "RENAME_DICT": {
        "SOURCE": Path(settings.DATA_PATH, settings.DR5_CLUSTERS_ROUTE),
        "TARGET": settings.DR5_CLUSTERS_PATH,
    },
    "URL": "https://lambda.gsfc.nasa.gov/data/suborbital/ACT/ACT_dr5/DR5_cluster-catalog_v1.1.fits",
    # "FALLBACK_URL": "https://lambda.gsfc.nasa.gov/data/suborbital/ACT/ACT_dr5/DR5_cluster-catalog_v1.1.fits",
    "OUTPUT_PATH": str(settings.DR5_CLUSTERS_PATH),
}

settings.DR6_CONFIG = {
    "RENAME_DICT": {
        "SOURCE": Path(settings.DATA_PATH, settings.DR6_CLUSTERS_ROUTE),
        "TARGET": settings.DR6_CLUSTERS_PATH,
    },
    "URL": "https://extragalactic.phys.wits.ac.za/act-dr6-clusters/v1.0/products/DR6_cluster-catalog_v1.0.fits",
    "OUTPUT_PATH": str(settings.DR6_CLUSTERS_PATH),
}

settings.SGA_CONFIG = {
    "RENAME_DICT": {
        "SOURCE": Path(settings.DATA_PATH, settings.SGA_ROUTE),
        "TARGET": settings.SGA_PATH,
    },
    "URL": "https://portal.nersc.gov/project/cosmo/data/sga/2020/SGA-2020.fits",
    # "FALLBACK_URL" : 'https://portal.nersc.gov/project/cosmo/data/sga/2020/SGA-2020.fits',
    "OUTPUT_PATH": str(settings.SGA_PATH),
}

settings.SPT100_CONFIG = {
    "RENAME_DICT": {
        "SOURCE": Path(settings.DATA_PATH, settings.SPT100_ROUTE),
        "TARGET": settings.SPT100_PATH,
    },
    "URL": "https://lambda.gsfc.nasa.gov/data/suborbital/SPT/sptpol100/sptpol100d_catalog_huang19.fits",
    # "FALLBACK_URL" : 'https://lambda.gsfc.nasa.gov/data/suborbital/SPT/sptpol100/sptpol100d_catalog_huang19.fits',
    "OUTPUT_PATH": str(settings.SPT100_PATH),
}

settings.ACT_MCMF_CONFIG = {
    "RENAME_DICT": {
        "SOURCE": Path(settings.DATA_PATH, settings.ACT_MCMF_ROUTE),
        "TARGET": Path(settings.ACT_MCMF_PATH),
    },
    "URL": "https://vizier.cds.unistra.fr/viz-bin/VizieR-3?-source=J/A+A/690/A322/catalog",
    "FALLBACK_URL": "https://vizier.cds.unistra.fr/viz-bin/VizieR-3?-source=J/A+A/690/A322/catalog",
    "OUTPUT_PATH": str(Path(settings.ACT_MCMF_PATH)),
}

settings.ACT_PLACNK_DR4DR6_COADD_AA_DAYNIGHT_F090_MAP_CONFIG = {
        "RENAME_DICT": {
            "SOURCE": Path(settings.DATA_PATH, settings.ACT_PLACNK_DR4DR6_COADD_AA_DAYNIGHT_F090_MAP_ROUTE),
            "TARGET": settings.ACT_PLACNK_DR4DR6_COADD_AA_DAYNIGHT_F090_MAP_PATH,
        },
        "URL": "https://lambda.gsfc.nasa.gov/data/act/maps/published/act-planck_dr4dr6_coadd_AA_daynight_f090_map.fits",
        "OUTPUT_PATH": str(settings.ACT_PLACNK_DR4DR6_COADD_AA_DAYNIGHT_F090_MAP_PATH),
}


settings.ACT_PLACNK_DR4DR6_COADD_AA_DAYNIGHT_F150_MAP_CONFIG = {
        "RENAME_DICT": {
            "SOURCE": Path(settings.DATA_PATH, settings.ACT_PLACNK_DR4DR6_COADD_AA_DAYNIGHT_F150_MAP_ROUTE),
            "TARGET": settings.ACT_PLACNK_DR4DR6_COADD_AA_DAYNIGHT_F150_MAP_PATH,
        },
        "URL": "https://lambda.gsfc.nasa.gov/data/act/maps/published/act-planck_dr4dr6_coadd_AA_daynight_f150_map.fits",
        "OUTPUT_PATH": str(settings.ACT_PLACNK_DR4DR6_COADD_AA_DAYNIGHT_F150_MAP_PATH),
}

settings.ACT_PLACNK_DR6_02_COADD_AA_DAYNIGHT_F220_MAP_CONFIG = {
        "RENAME_DICT": {
            "SOURCE": Path(settings.DATA_PATH, settings.ACT_PLACNK_DR6_02_COADD_AA_DAYNIGHT_F220_MAP_ROUTE),
            "TARGET": settings.ACT_PLACNK_DR6_02_COADD_AA_DAYNIGHT_F220_MAP_PATH,
        },
        "URL": "https://lambda.gsfc.nasa.gov/data/act/maps/published/act-planck_dr6.02_coadd_AA_daynight_f220_map.fits",
        "OUTPUT_PATH": str(settings.ACT_PLACNK_DR6_02_COADD_AA_DAYNIGHT_F220_MAP_PATH),
    }

settings.ACT_FULL_SKY_CONFIGS = {
    "f090": settings.ACT_PLACNK_DR4DR6_COADD_AA_DAYNIGHT_F090_MAP_CONFIG,
    "f150": settings.ACT_PLACNK_DR4DR6_COADD_AA_DAYNIGHT_F150_MAP_CONFIG,
    "f220": settings.ACT_PLACNK_DR6_02_COADD_AA_DAYNIGHT_F220_MAP_CONFIG,
}

settings.READY_TRAIN_DATA_CONFIG_WISE = {
    "NAME": "WISE train",
    "URL": "https://minio.smtornado.ru/galaxy-bucket/data_v8.zip",
    "OUTPUT_PATH": str(Path(settings.DATA_PATH)),
    "ZIP_PATH": Path(settings.DATA_PATH, "train_data.zip"),
    "DATAPARTS": [util.DataPart.TRAIN, 
                  util.DataPart.VALIDATE, 
                  util.DataPart.TEST,
                  util.DataPart.OTHERS #TODO: move to segmentaton (?)
                  ]
}

settings.READY_SEGMENTATION_DATA_CONFIG_WISE = {
    "NAME": "WISE segmentation",
    "URL": "https://minio.smtornado.ru/galaxy-bucket/samples_WISE_v3.zip",
    "OUTPUT_PATH": str(Path(settings.SEGMENTATION_PATH)),
    "ZIP_PATH": Path(settings.DATA_PATH, "segmentation_samples.zip"),
    "DATAPARTS": [util.SampleName2.CLUSTER_SMALL,
                  util.SampleName2.NEGATIVE_SMALL,
                  util.SampleName2.OTHER_SMALL]
}

settings.READY_W1W2_DATA_CONFIG_WISE = {
    "NAME": "WISE W1 W2 channels",
    "URL": "https://minio.smtornado.ru/galaxy-bucket/W1W2_v4.zip",
    "OUTPUT_PATH": str(Path(settings.DATA_PATH)),
    "ZIP_PATH": Path(settings.DATA_PATH, "W1W2.zip"),
    "DATAPARTS": [util.DataPart.WISE_TO_NORMALIZE]
}


settings.READY_TRAIN_DATA_CONFIG_ACT = { #includes normalization sample
    "NAME": "ACT train",
    "URL": "https://minio.smtornado.com/galaxy-bucket/ACTdr6_v2.zip",
    "OUTPUT_PATH": str(Path(settings.STORAGE_PATH)),
    "ZIP_PATH": Path(settings.STORAGE_PATH, "train_data.zip"),
    "DATAPARTS": [util.DataPart.TRAIN, 
                  util.DataPart.VALIDATE, 
                  util.DataPart.TEST,
                  util.DataPart.ACT_TO_NORMALIZE
                  ],
    "STORED_NAME": "ACTdr6",
    "RENAME": "data"
}

settings.READY_SEGMENTATION_DATA_CONFIG_ACT = {
    "NAME": "ACT segmentation",
    "URL": "https://minio.smtornado.com/galaxy-bucket/samples_ACTdr6_v2.zip",
    "OUTPUT_PATH": str(Path(settings.SEGMENTATION_PATH)),
    "ZIP_PATH": Path(settings.DATA_PATH, "segmentation_samples.zip"),
    "DATAPARTS": [util.SampleName2.CLUSTER_SMALL,
                  util.SampleName2.NEGATIVE_SMALL,
                  util.SampleName2.OTHER_SMALL],
    "STORED_NAME": "samples_ACTdr6",
    "RENAME": "samples"
}


settings.WISE_DATA = [
    settings.READY_TRAIN_DATA_CONFIG_WISE,
    settings.READY_W1W2_DATA_CONFIG_WISE
]

settings.ACT_DATA = [
    settings.READY_TRAIN_DATA_CONFIG_ACT
]



required_paths = [
    settings.STORAGE_PATH,
    settings.METRICS_PATH,
    settings.DATA_PATH,
    settings.DESCRIPTION_PATH,
    settings.BEST_MODELS_PATH,
    settings.SEGMENTATION_PATH,
    settings.SEGMENTATION_SAMPLES_PATH,
    settings.SEGMENTATION_SAMPLES_DESCRIPTION_PATH,
    settings.SEGMENTATION_MAPS_PATH,
    settings.SEGMENTATION_FULL_SKY_PATH,
    settings.PREDICTIONS_PATH, #TODO: check if it is needed
]


for path in required_paths:
    os.makedirs(path, exist_ok=True)


# `envvar_prefix` = export envvars with `export DYNACONF_FOO=bar`.
# `settings_files` = Load these files in the order.
