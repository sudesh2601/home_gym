# Exercise Tracking Application

A machine learning-based exercise tracking and form correction application that analyzes workout videos and images to provide real-time feedback on exercise form.

## Features

- Exercise form detection and analysis for multiple workout types:
  - Burpees
  - Jumping Jacks
  - Lunges
  - Mountain Climbers
  - Planks
  - Push-ups
  - Squats

- Real-time form correction feedback
- User authentication (login/signup)
- Workout tracking dashboard
- Video and image analysis using machine learning

## Project Structure

```
.
├── app.py                 # Main Flask application
├── requirements.txt       # Python dependencies
├── frontend/             # Web interface
│   ├── static/          # CSS and static files
│   └── templates/       # HTML templates
├── workouts/            # Exercise-specific modules
├── data/                # Training datasets and media
│   ├── */images/        # Exercise images (correct/incorrect)
│   ├── */video/         # Exercise videos
│   └── *_dataset.csv    # Training data
└── notebook/            # Jupyter notebooks for model development
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/exercise-tracker.git
cd exercise-tracker
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Run the application:
```bash
python app.py
```

The application will be available at `http://localhost:5000`

## License

This project is licensed under the MIT License - see LICENSE file for details.
