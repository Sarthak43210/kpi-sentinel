pipeline {
    agent any

    stages {
        stage('Pull Source Code') {
            steps {
                echo 'Pulling source code...'
                checkout scm
            }
        }

        stage('Verify Source Code') {
            steps {
                echo 'Source code downloaded successfully!'
                bat 'dir'
            }
        }
    }
}