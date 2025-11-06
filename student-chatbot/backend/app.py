from flask import Flask, request, jsonify
from flask_cors import CORS
from chatbot import StudentChatbot
from database import Database
import json

app = Flask(__name__)
CORS(app)

chatbot = StudentChatbot()
db = Database()

@app.route('/api/chat', methods=['POST'])
def chat():
    """Handle chat messages"""
    try:
        data = request.json
        message = data.get('message', '')
        session_id = data.get('session_id', 'default')
        
        if not message:
            return jsonify({'error': 'Message is required'}), 400
        
        response = chatbot.process_message(message, session_id)
        return jsonify(response)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/student/<roll_number>', methods=['GET'])
def get_student(roll_number):
    """Get student information by roll number"""
    try:
        student = db.get_student(roll_number)
        
        if not student:
            return jsonify({'error': 'Student not found'}), 404
        
        return jsonify(student)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/student/<roll_number>', methods=['PUT'])
def update_student(roll_number):
    """Update student information"""
    try:
        data = request.json
        field = data.get('field')
        value = data.get('value')
        
        if not field or value is None:
            return jsonify({'error': 'Field and value are required'}), 400
        
        # Validate field name to prevent SQL injection
        allowed_fields = [
            'name', 'branch', 'year', 'email', 'phone', 'aadhar',
            'attendance_percentage', 'projects_completed', 'project_details',
            'certifications', 'marks', 'address', 'date_of_birth',
            'guardian_name', 'guardian_phone'
        ]
        
        if field not in allowed_fields:
            return jsonify({'error': 'Invalid field name'}), 400
        
        # Convert value to JSON string if it's a dict or list
        if isinstance(value, (dict, list)):
            value = json.dumps(value)
        
        db.update_student(roll_number, field, value)
        
        return jsonify({
            'message': 'Student information updated successfully',
            'roll_number': roll_number,
            'field': field
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/students', methods=['GET'])
def get_all_students():
    """Get list of all students"""
    try:
        students = db.get_all_roll_numbers()
        return jsonify(students)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'message': 'Student Chatbot API is running'})

if __name__ == '__main__':
    print("🚀 Starting Student Chatbot API...")
    print("📊 Database initialized with sample data")
    print("🌐 Server running on http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)
