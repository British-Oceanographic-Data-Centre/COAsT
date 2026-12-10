from setuptools import setup
from sys import argv
from types import SimpleNamespace

with open("README.md", "r") as fh:
    long_description = fh.read()

PACKAGE = SimpleNamespace(
    **{
        "name": "COAsT",
        "version": "3.4.1",
        "description": "This is the Coast Ocean Assessment Tool",
        "long_description": long_description,
        "long_description_content_type": "text/markdown",
        "url": "https://www.bodc.ac.uk",
        "download_url": "https://github.com/British-Oceanographic-Data-Centre/COAsT/",
        "author": "British Oceanographic Data Centre (BODC)",
        "author_email": "bodcsoft@bodc.ac.uk",
        "license": "MIT License",
        "license_family": "OTHER",
        "setup_requires": ["wheel"],
        "classifiers": [
            "Development Status :: 2 - Pre-Alpha",
            "Intended Audience :: Science/Research",
            "Topic :: Scientific/Engineering :: Hydrology",
            "Programming Language :: Python :: 3",
            "Programming Language :: Python :: 3.10",
            "Programming Language :: Python :: 3.11",
            "Programming Language :: Python :: 3.12",
        ],
        "keywords": ["NEMO", "shallow water", "ocean assessment"],
        "project_urls": {"documentation": "https://british-oceanographic-data-centre.github.io/COAsT/"},
        "install_requires": [
            "cython>=3.0",
            "PyYAML>=6.0,<7",
            "oyaml>=1.0",
            # Testing
            "pytest>=8.4,<9",
            "pytest-mock>=3.15",
            # Core scientific stack
            "numpy==1.26.4",
            "dask==2024.8.0",
            "dask[complete]==2024.8.0",
            "xarray[complete]==2023.7.0",
            "matplotlib>=3.10",
            "netCDF4>=1.7.4",
            "scipy>=1.15.2",
            "gsw>=3.6.20",
            "utide>=0.3.1",
            "scikit-learn==1.6.1",
            "scikit-image==0.24.0",
            "statsmodels==0.14.4",
            # Data access
            "pydap>=3.5.9,<3.5.11",  # pydap.cas.get_cookies gets removed in newer versions.
            "requests>=2.34",
            "aiohttp>=3.14",
            # Utilities
            "pytz>=2026.3",
            "pandas<3",
            "lxml>=5,<6",
            "tqdm>=4.70",
            "pyproj>=3.7",
            "cartopy>=0.25",
            "h5py>=3.16",
            # Avoid zarr v3 until tested
            "zarr>=2.18.3,<3",
            "pip>=25.1.1",
            # "spyder==6.0.7",      # not strictly needed for COAsT, but useful for development
            # "jupyterlab==4.4.3",  # not strictly needed for COAsT, but useful for development
            # "xesmf>=0.3.0",  # Optional. Not part of main package
            # "esmpy>=8.0.0",  # Optional. Not part of main package
        ],
        "python_requires": ">=3.10,<3.13",
        "packages": ["coast", "coast.data", "coast._utils", "coast.diagnostics"],
        "include_package_data": True,
        "github": "British-Oceanographic-Data-Centre",
    }
)


def generate_conda(directory="conda"):
    import oyaml as yaml  # OYaml is used to preserve the order of the metadata dict in YAML output
    from collections import OrderedDict
    from os import path

    requirements = PACKAGE.install_requires + ["python", "pip"]

    package_metadata = OrderedDict(
        {
            "package": {"name": PACKAGE.name.lower(), "version": PACKAGE.version},
            "source": {
                "url": f"https://pypi.io/packages/source/{PACKAGE.name[0]}/{PACKAGE.name}/{PACKAGE.name}-{PACKAGE.version}.tar.gz"
            },
            "build": {"number": 0, "script": "{{ PYTHON }} -m pip install . --no-deps --ignore-installed -vv "},
            "requirements": {"host": requirements, "run": requirements},
            "test": {"imports": ["coast"]},
            "about": {
                "home": PACKAGE.url,
                "license": PACKAGE.license,
                "license_family": PACKAGE.license_family,
                "license_file": "",
                "summary": PACKAGE.description,
                "doc_url": "",
                "dev_url": "",
            },
            "extra": {"recipe-maintainers": [PACKAGE.github]},
        }
    )

    yaml_path = path.join(directory, "meta.yaml")
    yaml.Dumper.ignore_aliases = lambda *args: True  # Dummy function to return true
    with open(yaml_path, "w") as meta_file:
        yaml.dump(package_metadata, meta_file)


if __name__ == "__main__":
    if argv[1] == "conda":
        generate_conda()
    else:
        setup(
            name=PACKAGE.name,
            version=PACKAGE.version,
            description=PACKAGE.description,
            long_description=PACKAGE.long_description,
            long_description_content_type=PACKAGE.long_description_content_type,
            url=PACKAGE.url,
            download_url=PACKAGE.download_url,
            author=PACKAGE.author,
            author_email=PACKAGE.author_email,
            license=PACKAGE.license,  # TODO,
            setup_requires=PACKAGE.setup_requires,
            classifiers=PACKAGE.classifiers,
            keywords=PACKAGE.keywords,
            project_urls=PACKAGE.project_urls,
            install_requires=PACKAGE.install_requires,
            python_requires=PACKAGE.python_requires,
            packages=PACKAGE.packages,
            include_package_data=PACKAGE.include_package_data,
        )
