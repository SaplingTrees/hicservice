from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from settings import Settings
from api import create_api
from data_manager import DataManager
from normalization.jobs import NormalizationJobManager
from normalization.stats import StatsManager

settings = Settings()

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Tile-Max-Value"],
)

data_manager = DataManager(settings)
stats_manager = StatsManager(data_manager, settings)
job_manager = NormalizationJobManager(data_manager, stats_manager, settings)

create_api(app, settings, data_manager, stats_manager, job_manager)

# Statistics are data-wide constants; compute them once at startup in the
# background and keep serving tiles while they are being prepared.
stats_manager.start_background()


@app.on_event("shutdown")
def _shutdown() -> None:
    job_manager.shutdown()


# Run by using fastapi dev in the python env terminal
if __name__ == '__main__':
    print('Henlo')
