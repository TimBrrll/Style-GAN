#!/bin/sh

uvicorn backend.predict.predict:app --reload --port 3000