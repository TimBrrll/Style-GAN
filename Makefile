serve: 
	poetry run uvicorn backend.predict.predict:app --reload --port 3000

frontend:
	cd frontend
	npm install
	npm run dev