import { asset } from '../lib/site'

function lectureFile(id, relativePath) {
  return asset(`content/lectures/${id}/${relativePath}`)
}

function fileType(filename) {
  if (filename.endsWith('.ipynb')) return 'Notebook'
  if (filename.endsWith('.py')) return 'Python'
  if (filename.endsWith('.zip')) return 'Bundle'
  if (filename.endsWith('.csv')) return 'CSV'
  if (filename.endsWith('.txt')) return 'Text'
  if (filename.endsWith('.png')) return 'Image'
  return 'File'
}

function fileItem(id, folder, filename, title, size) {
  return {
    kind: 'file',
    title,
    filename,
    type: fileType(filename),
    url: lectureFile(id, `${folder}/${filename}`),
    ...(size ? { size } : {}),
  }
}

function linkItem(title, url, note, recordingUrl) {
  return {
    kind: 'link',
    title,
    url,
    note,
    ...(recordingUrl ? { recordingUrl } : {}),
  }
}

export const course = {
  title: 'Artificial Intelligence',
  shortTitle: 'AI Course',
  tagline: 'Lectures · Labs · Projects',
  instructor: 'Imran Nawar',
  repo: 'https://github.com/ImranNawar/artificial-intelligence-course',
  blurb:
    'A practical path from Python and data analysis to machine learning, deep learning, computer vision, NLP, and cloud AI services.',
}

export const deliveries = [
  {
    program: 'Artificial Intelligence (Machine Learning & Deep Learning)',
    venue: 'Corvit Networks, Islamabad',
    partner: "Prime Minister's Special Initiative for Youth · NAVTTC",
    students: 20,
    period: 'Dec 2024 - Mar 2025',
    note: 'The first version of the content developed while delievering this course, from python to deep learning.',
  },
  {
    program: 'HCCDA-AI: Huawei Cloud Certified Developer Associate (AI)',
    venue: 'Corvit Networks, Islamabad',
    partner: 'Huawei · NAVTTC',
    students: 50,
    period: 'May 2025 - Aug 2025',
    note: 'The course content refined further and added Huawei Cloud AI services, ModelArts, and KooLabs to the curriculum.',
  },
  {
    program: 'HCCDA-AI: Huawei Cloud Certified Developer Associate (AI)',
    venue: 'MetaPi Technologies, Mardan',
    partner: 'Huawei · NAVTTC',
    students: 50,
    period: 'Sep 2026 - Dec 2026',
    note: 'The latest delivery, where the course content refined further again and added some new topics and lectures.',
  },
]

export const originNote =
  'The earliest versions of several lectures started at the Digital Image Processing Lab, Islamia College Peshawar. Across these deliveries, they were refined and completed with help from open educational resources shared online.'

export const quizzes = [
  { id: 'quiz-1', title: 'Quiz I', url: asset('content/quizzes/quiz-1.pdf') },
  { id: 'quiz-2', title: 'Quiz II', url: asset('content/quizzes/quiz-2.pdf') },
  { id: 'mid-term-paper', title: 'Mid-Term Paper', url: asset('content/quizzes/mid-term-paper.pdf') },
  { id: 'quiz-3', title: 'Quiz III', url: asset('content/quizzes/quiz-3.pdf') },
  { id: 'quiz-4', title: 'Quiz IV', url: asset('content/quizzes/quiz-4.pdf') },
]

export const topics = [
  {
    title: 'Python programming',
    moduleId: 'python',
    summary: 'Syntax, control flow, functions, object-oriented design, exceptions, and files.',
  },
  {
    title: 'EDA libraries',
    moduleId: 'eda',
    summary: 'NumPy, Pandas, Matplotlib, Seaborn, and Plotly for analysis and visualaizations.',
  },
  {
    title: 'Machine Learning',
    moduleId: 'ml',
    summary: 'Regression, classification, regularization, and scikit-learn pipelines.',
  },
  {
    title: 'Artificial Neural Networks',
    moduleId: 'dl',
    summary: 'Artificial Neuron, forward and back propagation, and classification labs.',
  },
  {
    title: 'Deep Learning & Computer Vision',
    moduleId: 'cv',
    summary: 'CNNs, transfer learning, object detection, segmentation, and tracking.',
  },
  {
    title: 'Sequence Learning & NLP',
    moduleId: 'nlp',
    summary: 'RNN, LSTM, GRU, NLP pipelines, and sentiment analysis.',
  },
  {
    title: 'Huawei Cloud AI Services',
    moduleId: 'huawei',
    summary: 'ModelArts, KooLabs, and cloud labs on Huawei Cloud.',
  },
  {
    title: 'Generative AI',
    moduleId: 'genai',
    summary: 'Google AI Studio, Gemini APIs, and applied generation projects.',
  },
  {
    title: 'Agentic AI',
    moduleId: 'genai',
    summary: 'Tools, agents, and building a research agent.',
  },
]

export const modules = [
  { id: 'orientation', title: 'Getting Started', lectureIds: ['01'] },
  { id: 'python', title: 'Python Programming', lectureIds: ['02', '03', '04'] },
  { id: 'eda', title: 'Exploratory Data Analysis', lectureIds: ['05', '06'] },
  { id: 'viz', title: 'Data Visualization', lectureIds: ['07'] },
  { id: 'tools', title: 'Tools & Cloud Setup', lectureIds: ['08', '09'] },
  { id: 'ml', title: 'Machine Learning', lectureIds: ['10', '11', '12', '13', '14', '15', '16'] },
  { id: 'revision', title: 'Revision & Cloud Practice', lectureIds: ['17'] },
  { id: 'dl', title: 'Neural Networks & Deep Learning', lectureIds: ['18', '19', '20'] },
  { id: 'huawei', title: 'Huawei Cloud AI', lectureIds: ['21'] },
  { id: 'cv', title: 'Computer Vision in Practice', lectureIds: ['22', '23', '24'] },
  { id: 'nlp', title: 'Sequence Learning & NLP', lectureIds: ['25', '26'] },
  { id: 'genai', title: 'Generative & Agentic AI', lectureIds: ['27', '28', '29'] },
  { id: 'next', title: 'Coming Next', lectureIds: ['30', '31', '32'] },
]

export const lectures = [
  {
    id: '01',
    title: 'Course Overview & Orientation',
    summary: 'What AI is, why it matters now, career paths, and the tools used throughout the course.',
    slides: [{ label: 'Slides', url: lectureFile('01', 'lecture-01.pdf') }],
    labs: [],
    practice: [],
    projects: [],
  },
  {
    id: '02',
    title: 'Python Fundamentals I',
    summary: 'Environment setup (Anaconda), variables, data types, conditionals, and loops.',
    slides: [{ label: 'Slides', url: lectureFile('02', 'lecture-02.pdf') }],
    labs: [
      fileItem('02', 'labs', 'lab_python_fundamentals_1.ipynb', 'Lab 1: Getting started'),
      fileItem('02', 'labs', 'lab_python_fundamentals_2.ipynb', 'Lab 2: Data types and operators'),
      fileItem('02', 'labs', 'lab_python_fundamentals_3.ipynb', 'Lab 3: Control flow'),
    ],
    practice: [
      fileItem('02', 'practice', 'practice_1.ipynb', 'Practice 1'),
      fileItem('02', 'practice', 'practice_2.ipynb', 'Practice 2'),
    ],
    projects: [],
  },
  {
    id: '03',
    title: 'Python Fundamentals II: Functions & OOP',
    summary: 'Functions, arguments, classes, objects, inheritance, and the Method Resolution Order.',
    slides: [{ label: 'Slides', url: lectureFile('03', 'lecture-03.pdf') }],
    labs: [
      fileItem('03', 'labs', 'lab_python_fundamentals_4.ipynb', 'Lab 4: Functions'),
      fileItem('03', 'labs', 'lab_python_fundamentals_5.ipynb', 'Lab 5: Classes and objects'),
      fileItem('03', 'labs', 'lab_python_fundamentals_6.ipynb', 'Lab 6: Inheritance'),
      fileItem('03', 'labs', 'MRO.ipynb', 'Method Resolution Order'),
    ],
    practice: [
      fileItem('03', 'practice', 'practice_functions.ipynb', 'Practice: Functions'),
      fileItem('03', 'practice', 'practice_oop1.ipynb', 'Practice: OOP'),
    ],
    projects: [],
  },
  {
    id: '04',
    title: 'Python Fundamentals III: OOP Pillars, Exceptions & Files',
    summary: 'Polymorphism, abstraction, encapsulation, exception handling, and file handling.',
    slides: [{ label: 'Slides', url: lectureFile('04', 'lecture-04.pdf') }],
    labs: [
      fileItem('04', 'labs', '_polymorphism.ipynb', 'Polymorphism'),
      fileItem('04', 'labs', '_encapsulation.ipynb', 'Encapsulation'),
      fileItem('04', 'labs', '_abstration.ipynb', 'Abstraction'),
      fileItem('04', 'labs', 'exception_handling.ipynb', 'Exception handling'),
      fileItem('04', 'labs', 'lab_python_fundamentals_7_polymorphism.ipynb', 'Lab 7: Polymorphism'),
      fileItem('04', 'labs', 'lab_python_fundamentals_8_exception_handling.ipynb', 'Lab 8: Exception handling'),
      fileItem('04', 'labs', 'lab_python_fundamentals_9_file_handling.ipynb', 'Lab 9: File handling'),
    ],
    practice: [fileItem('04', 'practice', 'practice_file_handling.ipynb', 'Practice: File handling')],
    projects: [
      fileItem('04', 'projects', 'pdf_merger.py', 'PDF merger'),
      fileItem('04', 'projects', '_drink_water.py', 'Drink water reminder'),
      fileItem('04', 'projects', 'ToDoListProject.py', 'To-do list'),
    ],
  },
  {
    id: '05',
    title: 'NumPy for Exploratory Data Analysis',
    summary: 'Arrays, indexing, broadcasting, and numerical operations.',
    slides: [{ label: 'Slides', url: lectureFile('05', 'lecture-05.pdf') }],
    labs: [
      fileItem('05', 'labs', 'numpy_lab.ipynb', 'NumPy lab'),
      fileItem('05', 'labs', 'slicing_task.ipynb', 'Slicing task'),
      fileItem('05', 'labs', 'workflow.ipynb', 'NumPy workflow'),
      fileItem('05', 'labs', 'data.txt', 'Sample data (data.txt)'),
    ],
    practice: [fileItem('05', 'practice', 'practice_numpy.ipynb', 'Practice: NumPy')],
    projects: [],
  },
  {
    id: '06',
    title: 'Pandas for Exploratory Data Analysis',
    summary: 'Series, DataFrames, missing data, groupby, and a Titanic analysis.',
    slides: [{ label: 'Slides', url: lectureFile('06', 'lecture-06.pdf') }],
    labs: [
      fileItem('06', 'labs', 'pandas_lab.ipynb', 'Pandas lab'),
      fileItem('06', 'labs', 'titanic_analysis.ipynb', 'Titanic analysis'),
      fileItem('06', 'labs', 'data.csv', 'Sample data (data.csv)'),
    ],
    practice: [
      fileItem('06', 'practice', 'practice_pandas.ipynb', 'Practice: Pandas'),
      fileItem('06', 'practice', 'task_eda_on_dataset.ipynb', 'Task: EDA on a dataset'),
    ],
    projects: [],
  },
  {
    id: '07',
    title: 'Data Visualization with Python',
    summary:
      'Basic and advanced plots for numeric, categorical, and time-series data, interactive Plotly charts, and image visualization.',
    slides: [{ label: 'Slides', url: lectureFile('07', 'lecture-07.pdf') }],
    labs: [
      fileItem('07', 'labs', 'data-visualization-code.zip', 'All visualization labs (9 notebooks + data & images)', '11.8 MB'),
    ],
    practice: [],
    projects: [],
  },
  {
    id: '08',
    title: 'Introduction to Version Control: Git & GitHub',
    summary: 'Repositories, commits, branches, .gitignore, open-source contributions, and the core Git workflow.',
    slides: [{ label: 'Slides', url: lectureFile('08', 'lecture-08.pdf') }],
    labs: [fileItem('08', 'labs', 'git-github-demo-notes.txt', 'Demo walkthrough: Git install, GitHub signup, and running a repo')],
    practice: [],
    projects: [],
  },
  {
    id: '09',
    title: 'Course Revision & Huawei Cloud Account Registration',
    summary: 'A revision checkpoint and registration of Huawei Cloud accounts for the upcoming cloud labs.',
    slides: [{ label: 'Slides', url: lectureFile('09', 'lecture-09.pdf') }],
    labs: [],
    practice: [],
    projects: [],
  },
  {
    id: '10',
    title: 'Introduction to Machine Learning',
    summary: 'Traditional programming vs. ML, types of learning, the ML workflow, features, and evaluation.',
    slides: [{ label: 'Slides', url: lectureFile('10', 'lecture-10.pdf') }],
    labs: [],
    practice: [],
    projects: [],
  },
  {
    id: '11',
    title: 'How Models Learn: Simple Linear Regression',
    summary: 'Hypothesis, cost function, and gradient descent, implemented from scratch on the ex2 dataset.',
    slides: [{ label: 'Slides', url: lectureFile('11', 'lecture-11.pdf') }],
    labs: [fileItem('11', 'labs', 'simple-linear-regression-code.zip', 'Simple linear regression code (notebook + ex2 data)', '72 KB')],
    practice: [],
    projects: [],
  },
  {
    id: '12',
    title: 'Multiple Linear Regression',
    summary: 'Hypothesis, gradient descent, feature scaling, feature engineering, and the normal equation (ex3 dataset).',
    slides: [{ label: 'Slides', url: lectureFile('12', 'lecture-12.pdf') }],
    labs: [fileItem('12', 'labs', 'multiple-linear-regression-code.zip', 'Multiple linear regression code (notebook + ex3 data)', '150 KB')],
    practice: [],
    projects: [],
  },
  {
    id: '13',
    title: 'Logistic Regression',
    summary: 'Sigmoid function, binary cross-entropy loss, gradient descent, and Newton’s method (ex4 dataset).',
    slides: [{ label: 'Slides', url: lectureFile('13', 'lecture-13.pdf') }],
    labs: [fileItem('13', 'labs', 'logistic-regression-code.zip', 'Logistic regression code (notebook + ex4 data)', '140 KB')],
    practice: [],
    projects: [],
  },
  {
    id: '14',
    title: 'Regularization',
    summary: 'Overfitting and how regularization fixes it, for both linear and logistic regression (ex5 dataset).',
    slides: [{ label: 'Slides', url: lectureFile('14', 'lecture-14.pdf') }],
    labs: [fileItem('14', 'labs', 'regularization-code.zip', 'Regularization code (2 notebooks + ex5 data)', '350 KB')],
    practice: [],
    projects: [],
  },
  {
    id: '15',
    title: 'Practical Machine Learning with Scikit-Learn',
    summary: 'Data preprocessing, building and evaluating models, and implementing SVM, trees, and random forests.',
    slides: [{ label: 'Slides', url: lectureFile('15', 'lecture-15.pdf') }],
    labs: [
      fileItem('15', 'labs', 'sklearn-models-implementation.zip', 'Scikit-learn implementations: preprocessing and regression models (6 notebooks + datasets)', '230 KB'),
    ],
    practice: [],
    projects: [
      fileItem('15', 'projects', 'house-price-prediction-project.zip', 'House price prediction: EDA, preprocessing, model, and Streamlit app', '300 KB'),
    ],
  },
  {
    id: '16',
    title: 'Feature Descriptors, Face Detection & Classification Project',
    summary:
      'OpenCV image fundamentals (ORB/SIFT descriptors, Hough transform, Haar cascade face and eye detection) plus the ML classification project.',
    slides: [],
    task: {
      title: 'Task: Machine Learning Projects',
      url: lectureFile('16', 'task/task-machine-learning.pdf'),
    },
    labs: [
      fileItem('16', 'labs', 'feature-descriptors-face-detection.zip', 'Feature matching, face detection, and eye detection (notebooks + images + Haar cascades)', '3.5 MB'),
    ],
    practice: [],
    projects: [
      fileItem('16', 'projects', 'classification-project.zip', 'Image classification project: HOG + Logistic Regression/SVM, 3 classes, Streamlit app (includes dataset & trained model)', '51.2 MB'),
    ],
  },
  {
    id: '17',
    title: 'Course Revision & KooLabs Practice',
    summary: 'A revision session plus hands-on practice with Huawei Cloud KooLabs.',
    slides: [{ label: 'Slides', url: lectureFile('17', 'lecture-17.pdf') }],
    labs: [],
    practice: [],
    projects: [],
  },
  {
    id: '18',
    title: 'Artificial Neural Networks',
    summary: 'Neurons, activation functions, forward and back propagation, and training a 4-class classifier.',
    slides: [
      { label: 'Part 1', url: lectureFile('18', 'lecture-18.pdf') },
      { label: 'Part 2', url: lectureFile('18', 'lecture-18-part-2.pdf') },
    ],
    labs: [
      fileItem('18', 'labs', 'ann-code.zip', 'ANN classification lab, trained model, and Streamlit app (includes dataset)', '11.5 MB'),
    ],
    practice: [],
    projects: [],
  },
  {
    id: '19',
    title: 'Introduction to Deep Learning',
    summary: 'Perceptrons, optimization algorithms, dropout and early stopping, and modern architectures.',
    slides: [{ label: 'Slides', url: lectureFile('19', 'lecture-19.pdf') }],
    labs: [],
    practice: [],
    projects: [],
  },
  {
    id: '20',
    title: 'Convolutional Neural Networks',
    summary: 'Convolution, pooling, flatten, and dense layers, applied to MNIST handwritten digit classification.',
    slides: [{ label: 'Slides', url: lectureFile('20', 'lecture-20.pdf') }],
    task: {
      title: 'Task: CNN',
      url: lectureFile('20', 'task/task-cnn.pdf'),
    },
    labs: [
      fileItem('20', 'labs', 'cnn-code.zip', 'Activation functions, CNN, and MNIST classification (notebooks + saved model)', '1.7 MB'),
    ],
    practice: [],
    projects: [],
  },
  {
    id: '21',
    title: 'Huawei Cloud AI Services',
    summary: 'ECS, OBS, VPC, databases, ModelArts, AI Gallery, EI APIs, HiLens, and the open-source Pangu models.',
    slides: [{ label: 'Slides', url: lectureFile('21', 'lecture-21.pdf') }],
    labs: [],
    practice: [
      fileItem('21', 'practice', 'Koolab01_Using_Numpy_Arrays.png', 'KooLab 01: Using NumPy arrays'),
      linkItem(
        'KooLab 01: Using NumPy Arrays',
        'https://edu.huaweicloud.com/intl/en-us/lab/experiment-detail_2028',
        'HCCDA-AI course lab · Practice on Huawei Cloud',
        'https://drive.google.com/file/d/1Z-oLI8AF3baFr7lLaYQjOE2VALuvCHFE/view?usp=sharing',
      ),
      fileItem('21', 'practice', 'Koolab02_Using_Development_Tools_in_ModelArts_to_Learn_Python.png', 'KooLab 02: Development tools in ModelArts'),
      linkItem(
        'KooLab 02: Using Development Tools in ModelArts to Learn Python',
        'https://edu.huaweicloud.com/intl/en-us/lab/experiment-detail_2029',
        'HCCDA-AI course lab · Practice on Huawei Cloud',
        'https://drive.google.com/file/d/1HIg3orGzJ7WwpRW_5Fg-uSEpgD1l7IIe/view?usp=sharing',
      ),
      fileItem('21', 'practice', 'Koolab03_Goods_Recognition_in_Shopping_Malls_and_Supermarkets.png', 'KooLab 03: Goods recognition in supermarkets'),
      linkItem(
        'KooLab 03: Goods Recognition in Shopping Malls and Supermarkets',
        'https://edu.huaweicloud.com/intl/en-us/lab/experiment-detail_2031',
        'HCCDA-AI course lab · Practice on Huawei Cloud',
        'https://drive.google.com/file/d/12gQgKcyx0OgCoR6xiVqk7EmiNpisgnQG/view?usp=sharing',
      ),
      fileItem('21', 'practice', 'Koolab04_Rag_basics.png', 'KooLab 04: RAG basics'),
    ],
    projects: [],
  },
  {
    id: '22',
    title: 'Transfer Learning',
    summary: 'Pre-trained models, ImageNet families, ResNet, EfficientNet, MobileNet, and fine-tuning.',
    slides: [{ label: 'Slides', url: lectureFile('22', 'lecture-22.pdf') }],
    task: {
      title: 'Task: Transfer Learning',
      url: lectureFile('22', 'task/task-transfer-learning.pdf'),
    },
    labs: [],
    practice: [],
    projects: [
      fileItem('22', 'projects', 'pneumonia-classifier.zip', 'Pneumonia classifier: training, fine-tuned ResNet18, and Streamlit app', '40.8 MB'),
      linkItem('Facial Emotion Recognition', 'https://github.com/ImranNawar/facial-emotion-recognition', 'Compares fine-tuned VGG16, ResNet18, DenseNet121, ViT-B/16, and CLIP, with the best model deployed in a Streamlit app.'),
    ],
  },
  {
    id: '23',
    title: 'Image Classification, Object Detection & Segmentation',
    summary: 'Two-stage and one-stage detectors, YOLO v1 to v12, instance segmentation, and Segment Anything (SAM).',
    slides: [{ label: 'Slides', url: lectureFile('23', 'lecture-23.pdf') }],
    labs: [
      fileItem('23', 'labs', 'object-detection-code.zip', 'YOLO object detection on images and videos (notebook + models + media)', '17.9 MB'),
    ],
    practice: [],
    projects: [
      fileItem('23', 'projects', 'car-counter-project.zip', 'Car counter project: YOLO + SORT tracking', '18.6 MB'),
    ],
  },
  {
    id: '24',
    title: 'Object Detection Task & Fire Detection Project',
    summary: 'An applied object-detection session featuring the assigned task and a complete fire-detection project.',
    slides: [],
    task: {
      title: 'Task: Object Detection',
      url: lectureFile('24', 'task/task-object-detection.pdf'),
    },
    labs: [],
    practice: [
      fileItem('24', 'practice', 'Koolab__Custom_Algorithm_for_Image_Rec.png', 'KooLab: Custom algorithm for image recognition'),
      linkItem(
        'KooLab: Custom Algorithm for Image Recognition',
        'https://lab.huaweicloud.com/intl/en-us/testdetail_1875',
        'HCCDA-AI course lab · Practice on Huawei Cloud',
        'https://drive.google.com/file/d/1YeCerckyJD9WV0jL5APN5KDJNYZNR5Yr/view?usp=sharing',
      ),
    ],
    projects: [
      fileItem('24', 'projects', 'fire-detection-project.zip', 'Fire detection: YOLOv8n training, evaluation, and Streamlit app', '10.9 MB'),
    ],
  },
  {
    id: '25',
    title: 'Sequence Learning: RNN, LSTM & GRU',
    summary: 'Recurrent networks, backpropagation through time, LSTM and GRU cells, and combining CNNs with RNNs.',
    slides: [
      { label: 'Slides', url: lectureFile('25', 'lecture-25.pdf') },
      { label: 'RNN notes', url: lectureFile('25', 'rnn-notes.pdf') },
      { label: 'LSTM notes', url: lectureFile('25', 'lstm-notes.pdf') },
    ],
    labs: [
      fileItem('25', 'labs', 'activity-recognition.ipynb', 'Activity recognition: RNN vs. LSTM vs. GRU'),
      fileItem('25', 'labs', 'app.py', 'Activity recognition Streamlit app'),
    ],
    practice: [],
    projects: [],
  },
  {
    id: '26',
    title: 'Natural Language Processing',
    summary: 'The history of NLP, key approaches, the NLP pipeline, and core tasks such as sentiment analysis.',
    slides: [{ label: 'Slides', url: lectureFile('26', 'lecture-26.pdf') }],
    labs: [],
    practice: [],
    projects: [
      fileItem('26', 'projects', 'sentiment-analysis-project.zip', 'Sentiment analysis: Word2Vec + LSTM (PyTorch) with a Streamlit app', '23.4 MB'),
    ],
  },
  {
    id: '27',
    title: 'Generative AI with Google AI Studio',
    summary: 'Getting a Gemini API key and building applied generative-AI projects.',
    slides: [{ label: 'Slides', url: lectureFile('27', 'lecture-27.pdf') }],
    labs: [],
    practice: [],
    projects: [
      fileItem('27', 'projects', 'pashto-writer.zip', 'PashtoWriter: Roman Pashto to proper Pashto with Gemini (Streamlit)', '0.6 MB'),
      fileItem('27', 'projects', 'youtube-transcript-summarizer.zip', 'YouTube video transcript summarizer (Streamlit)'),
      fileItem('27', 'projects', 'imagestory-ai.zip', 'ImageStory-AI: web app built in Google AI Studio (React + Gemini)'),
    ],
  },
  {
    id: '28',
    title: 'Transformers & Vision Transformer',
    summary: 'The attention mechanism, the Transformer architecture, and the Vision Transformer (ViT).',
    slides: [{ label: 'Slides', url: lectureFile('28', 'lecture-28.pdf') }],
    labs: [],
    practice: [],
    projects: [],
  },
  {
    id: '29',
    title: 'Agentic AI & Course Wrap-up',
    summary: 'Agents and tools, building a research agent, and the final lecture.',
    slides: [
      { label: 'Agentic AI', url: lectureFile('29', 'lecture-29.pdf') },
      { label: 'Final lecture', url: lectureFile('29', 'lecture-29-final-lecture.pdf') },
    ],
    labs: [],
    practice: [],
    projects: [
      fileItem('29', 'projects', 'research-agent.zip', 'Research agent project (Python)'),
    ],
  },
  {
    id: '30',
    title: 'Deep Generative AI',
    summary: 'Autoencoders, VAEs, and GANs.',
    slides: [],
    labs: [],
    practice: [],
    projects: [],
  },
  {
    id: '31',
    title: 'Large Language Models',
    summary: 'How LLMs work, prompting, and applications.',
    slides: [],
    labs: [],
    practice: [],
    projects: [],
  },
  {
    id: '32',
    title: 'Vision-Language Models',
    summary: 'Multimodal models that see and read.',
    slides: [],
    labs: [],
    practice: [],
    projects: [],
  },
]

export function isReady(lecture) {
  return Boolean(
    (lecture.slides && lecture.slides.length > 0) ||
      lecture.task ||
      (lecture.labs && lecture.labs.length > 0) ||
      (lecture.practice && lecture.practice.length > 0) ||
      (lecture.projects && lecture.projects.length > 0)
  )
}

export function getLecture(id) {
  return lectures.find((lecture) => lecture.id === id)
}

export function getAdjacent(id) {
  const index = lectures.findIndex((lecture) => lecture.id === id)
  return {
    prev: index > 0 ? lectures[index - 1] : null,
    next: index >= 0 && index < lectures.length - 1 ? lectures[index + 1] : null,
  }
}

export function getModuleForLecture(id) {
  return modules.find((module) => module.lectureIds.includes(id))
}

export function downloadableFiles(lecture) {
  return [...lecture.labs, ...lecture.practice, ...lecture.projects].filter(
    (item) => item.kind === 'file'
  )
}

export const readyCount = lectures.filter(isReady).length
export const upcomingCount = lectures.length - readyCount
export const totalStudents = deliveries.reduce((sum, delivery) => sum + delivery.students, 0)