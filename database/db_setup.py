"""
Database setup and initialization
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import create_app, db


def init_database():
    """Initialize the database and create all tables"""
    app = create_app()

    with app.app_context():
        db.create_all()
        print("✅ Database initialized successfully!")
        print(f"📁 Database location: {app.config['SQLALCHEMY_DATABASE_URI']}")


if __name__ == '__main__':
    init_database()