# 🎓 AI-Powered Student Database Chatbot

An intelligent chatbot system designed for university Head of Department (HoD) to query and manage student information through a conversational AI interface, similar to ChatGPT and Perplexity.

## ✨ Features

### 🤖 AI-Powered Conversational Interface
- Natural language understanding for student queries
- Context-aware responses
- ChatGPT-like user experience
- Real-time message streaming

### 📊 Comprehensive Student Information
- **Academic Records**: Semester-wise marks, CGPA, subject scores
- **Contact Details**: Phone number, email, Aadhar number
- **Projects**: Completed projects with grades
- **Certifications**: Academic achievements and certifications
- **Attendance**: Attendance percentage with status indicators
- **Personal Details**: Name, branch, year, DOB, address, guardian information

### 🔄 Data Management
- Update student information through chat interface
- Secure field validation
- Audit logging for all changes
- Real-time database updates

### 🎨 Modern UI/UX
- Responsive design for web and mobile
- Beautiful gradient themes
- Smooth animations and transitions
- Quick action buttons for common queries
- Clean, icon-free interface

### 🔒 Security Features
- Input validation and sanitization
- SQL injection prevention
- CORS configuration
- Audit trail for modifications

## 🏗️ Architecture

### Backend (Python + Flask)
- **Framework**: Flask with Flask-CORS
- **Database**: SQLite with comprehensive schema
- **AI Engine**: Custom conversational AI with context management
- **API**: RESTful endpoints for all operations

### Frontend (React + Tailwind CSS)
- **Framework**: React with Vite
- **Styling**: Tailwind CSS for modern, responsive design
- **HTTP Client**: Axios for API communication
- **State Management**: React hooks

## 📁 Project Structure

```
student-chatbot/
├── backend/
│   ├── app.py              # Flask application and API endpoints
│   ├── chatbot.py          # AI chatbot logic and conversation handling
│   ├── database.py         # Database operations and schema
│   ├── requirements.txt    # Python dependencies
│   └── student_data.db     # SQLite database (auto-generated)
├── frontend/
│   ├── src/
│   │   ├── App.jsx         # Main React component
│   │   ├── App.css         # Custom styles
│   │   └── index.css       # Tailwind CSS imports
│   ├── package.json        # Node.js dependencies
│   └── vite.config.js      # Vite configuration
└── README.md
```

## 🚀 Installation & Setup

### Prerequisites
- Python 3.8 or higher
- Node.js 16 or higher
- npm or yarn

### Backend Setup

1. Navigate to the backend directory:
```bash
cd student-chatbot/backend
```

2. Install Python dependencies:
```bash
pip install -r requirements.txt
```

3. Start the Flask server:
```bash
python app.py
```

The backend will run on `http://localhost:5000`

### Frontend Setup

1. Navigate to the frontend directory:
```bash
cd student-chatbot/frontend
```

2. Install Node.js dependencies:
```bash
npm install
```

3. Start the development server:
```bash
npm run dev
```

The frontend will run on `http://localhost:5173`

## 💬 Usage Guide

### Querying Student Information

1. **Enter Roll Number**: Start by typing a 9-digit roll number (e.g., `202001234`)

2. **Select Information**: Use quick action buttons or type natural language queries:
   - "Show me marks"
   - "What's the phone number?"
   - "Tell me about projects"
   - "Show attendance"
   - "Personal details"

3. **Natural Conversation**: Ask follow-up questions naturally:
   - "What about certifications?"
   - "Show me another student"
   - "Update phone number"

### Updating Student Information

1. Type "update" or click the "Update Information" button
2. Select the field to update from the dropdown
3. Enter the new value
4. Click "Update" to save changes

### Sample Roll Numbers

The database comes pre-populated with 5 sample students:
- `202001234` - Rahul Sharma (Computer Science, Year 3)
- `202001235` - Priya Patel (Electronics, Year 3)
- `202001236` - Amit Kumar (Mechanical, Year 2)
- `202001237` - Sneha Reddy (Computer Science, Year 4)
- `202001238` - Vikram Singh (Civil, Year 3)

## 🔌 API Endpoints

### Chat Endpoint
```
POST /api/chat
Body: {
  "message": "string",
  "session_id": "string"
}
```

### Get Student
```
GET /api/student/:roll_number
```

### Update Student
```
PUT /api/student/:roll_number
Body: {
  "field": "string",
  "value": "any"
}
```

### Get All Students
```
GET /api/students
```

### Health Check
```
GET /api/health
```

## 🗄️ Database Schema

### Students Table
- `roll_number` (PRIMARY KEY)
- `name`, `branch`, `year`
- `email`, `phone`, `aadhar`
- `attendance_percentage`
- `projects_completed`, `project_details` (JSON)
- `certifications` (JSON)
- `marks` (JSON)
- `address`, `date_of_birth`
- `guardian_name`, `guardian_phone`

### Audit Log Table
- `id`, `roll_number`, `action`
- `field_changed`, `old_value`, `new_value`
- `timestamp`, `user`

## 🎯 Key Features Explained

### Conversational AI
The chatbot uses advanced pattern matching and context management to understand natural language queries. It maintains conversation history and can handle:
- Roll number recognition
- Multi-turn conversations
- Context switching between students
- Ambiguous query clarification

### Quick Actions
Pre-defined buttons for common queries provide a hybrid interface:
- Faster access to frequently requested information
- Guided user experience for new users
- Reduced typing for mobile users

### Update Functionality
Secure update mechanism with:
- Field validation
- Type checking
- Audit logging
- Real-time feedback

## 🔧 Configuration

### Backend Configuration
Edit `backend/app.py` to change:
- Server port (default: 5000)
- CORS settings
- Debug mode

### Frontend Configuration
Edit `frontend/src/App.jsx` to change:
- API URL (default: http://localhost:5000/api)
- UI theme colors
- Message display settings

## 🧪 Testing

### Backend Testing
```bash
# Test health endpoint
curl http://localhost:5000/api/health

# Test chat endpoint
curl -X POST http://localhost:5000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "202001234", "session_id": "test"}'

# Test get student
curl http://localhost:5000/api/student/202001234
```

### Frontend Testing
1. Open browser to `http://localhost:5173`
2. Test various conversation flows
3. Verify responsive design on mobile viewport
4. Test update functionality

## 🚀 Deployment

### Backend Deployment
- Can be deployed to Heroku, AWS, Google Cloud, or any Python hosting
- Ensure environment variables are set
- Use production WSGI server (gunicorn)

### Frontend Deployment
- Build for production: `npm run build`
- Deploy to Vercel, Netlify, or any static hosting
- Update API URL in production build

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📝 License

This project is open source and available under the MIT License.

## 👥 Support

For issues or questions, please open an issue on the repository.

---

Built with ❤️ for educational purposes
