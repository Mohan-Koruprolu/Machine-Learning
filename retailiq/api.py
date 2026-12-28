import logging
from fastapi import Depends,HTTPException
from pydantic import BaseModel, Field
from service import make_app
import workflow
logging.basicConfig(level=logging.INFO)
app,authorize=make_app("RetailIQ")

class Question(BaseModel):
    question:str=Field(min_length=1,max_length=1000)

@app.post("/v1/investigate",dependencies=[Depends(authorize)])
def investigate(body:Question):
    if not body.question.strip():
        raise HTTPException(422,"Question cannot be blank")
    return workflow.investigate(body.question)
