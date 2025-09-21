from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from ocr_service import router as ocr_router

app = FastAPI(title="VeriFi Backend", version="0.1")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(ocr_router)
