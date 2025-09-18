from fastapi import FastAPI
from ocr_service import router as ocr_router

app = FastAPI(title="VeriFi Backend", version="0.1")
app.include_router(ocr_router)
