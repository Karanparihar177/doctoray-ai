def shellCMD(cmd) {
    sh(script: cmd, returnStdout: true).trim()
}

def normalizeVersion(version) {
    def v = version?.trim()
    if (!v) {
        error 'VERSION parameter is required for production deployment'
    }
    return v.startsWith('v') ? v.substring(1) : v
}

pipeline {
    agent any
    options {
        timeout(time: 30, unit: 'MINUTES')
        skipDefaultCheckout(true)
    }
    parameters {
        string(
            name: 'VERSION',
            defaultValue: '',
            description: 'Version to deploy e.g. 1.0.0 (production only; checks out tag v{version})'
        )
    }
    environment {
        JENKINS_SSH_KEY_ID = 'jenkins-ssh-key'
        JENKINS_AWS_CREDENTIALS_ID = 'doctoray-deploy'
        AWS_REGION = 'eu-west-1'
        ECR_REGISTRY = '040395253263.dkr.ecr.eu-west-1.amazonaws.com'
        DOCKERHUB_USERNAME = 'doctorayaipoc'
        DOCKERHUB_PASSWORD = ''
        DEV_REPOSITORY = 'doctoray-ai'
        STAG_ECR_REPOSITORY = 'doctoray-staging'
        PROD_ECR_REPOSITORY = 'doctoray-prod'
        DEV_HOST = 'innvonix.in'
        STAG_AWS_HOST = '54.195.196.126'
        PROD_AWS_HOST = '52.214.168.237'
        AWS_DEPLOY_PATH = '/var/www/html/doctoray-frontend/docker-frontend-runner'
        DEV_DEPLOY_PATH = '/home/doctoray.dev.innvonix.in/ai-poc'
        AWS_USER = 'ubuntu'
        DEV_USER = 'docto5777'
    }
    stages {
        stage('Checkout') {
            steps {
                script {
                    def version = normalizeVersion(params.VERSION)
                    env.DEPLOY_VERSION = version
                    checkout scm
                }
            }
        }
        stage('Initialize') {
            steps {
                script {
                    if (env.BRANCH_NAME == 'live') {
                        env.DEPLOY_SCRIPT = 'deploy-production.sh'
                        env.BRANCH_DISPLAY_NAME = 'Production'
                    } else if (env.BRANCH_NAME == 'development') {
                        env.DEPLOY_SCRIPT = 'deploy-development.sh'
                        env.BRANCH_DISPLAY_NAME = 'Development'
                    } else if (env.BRANCH_NAME == 'staging') {
                        env.DEPLOY_SCRIPT = 'deploy-staging.sh'
                        env.BRANCH_DISPLAY_NAME = 'Staging'
                    } else {
                        error "Unsupported branch: ${env.BRANCH_NAME}. Deployment only supported for production and development."
                    }
                    echo "Branch: ${env.BRANCH_NAME}"
                    echo "Deploying to: ${env.BRANCH_DISPLAY_NAME}"
                    echo "Script: ${env.DEPLOY_SCRIPT}"
                    echo "Version: ${env.DEPLOY_VERSION} (image tag: v${env.DEPLOY_VERSION})"
                }
            }
        }
        stage('Setup Tools (Development)') {
            when {
                branch 'development'
            }
            steps {
                sh '''
                    bash jenkins-setup-node.sh
                    docker -v
                '''
            }
        }
        stage('Execute Deployment Script') {
            steps {
                script {
                    if (env.BRANCH_NAME == 'live') {
                        withCredentials([
                            sshUserPrivateKey(
                                credentialsId: "${env.JENKINS_SSH_KEY_ID}",
                                keyFileVariable: 'KEYFILE'
                            ),
                            [
                                $class: 'AmazonWebServicesCredentialsBinding',
                                credentialsId: "${env.JENKINS_AWS_CREDENTIALS_ID}",
                                accessKeyVariable: 'AWS_ACCESS_KEY_ID',
                                secretKeyVariable: 'AWS_SECRET_ACCESS_KEY'
                            ]
                        ]) {
                            sh """
                                export DEPLOY_VERSION='${env.DEPLOY_VERSION}'
                                export AWS_HOST='${env.PROD_AWS_HOST}'
                                export AWS_USER='${env.AWS_USER}'
                                export AWS_DEPLOY_PATH='${env.AWS_DEPLOY_PATH}'
                                export AWS_REGION='${env.AWS_REGION}'
                                export ECR_REGISTRY='${env.ECR_REGISTRY}'
                                export ECR_REPOSITORY='${env.PROD_ECR_REPOSITORY}'
                                bash deploy-production.sh
                            """
                        }
                    } else if (env.BRANCH_NAME == 'development') {
                        withCredentials([
                            sshUserPrivateKey(
                                credentialsId: "${env.JENKINS_SSH_KEY_ID}",
                                keyFileVariable: 'KEYFILE'
                            )
                        ]) {
                            sh """
                                export DEPLOY_VERSION='${env.DEPLOY_VERSION}'
                                export DEV_HOST='${env.DEV_HOST}'
                                export DEV_USER='${env.DEV_USER}'
                                export DEV_DEPLOY_PATH='${env.DEV_DEPLOY_PATH}'
                                export DOCKERHUB_USERNAME='${env.DOCKERHUB_USERNAME}'
                                export DOCKERHUB_PASSWORD='${env.DOCKERHUB_PASSWORD}'
                                export DOCKER_REPOSITORY='${env.DEV_REPOSITORY}'
                                bash deploy-development.sh
                            """
                        }
                    } else if (env.BRANCH_NAME == 'staging') {
                        withCredentials([
                            sshUserPrivateKey(
                                credentialsId: "${env.JENKINS_SSH_KEY_ID}",
                                keyFileVariable: 'KEYFILE'
                            ),
                            [
                                $class: 'AmazonWebServicesCredentialsBinding',
                                credentialsId: "${env.JENKINS_AWS_CREDENTIALS_ID}",
                                accessKeyVariable: 'AWS_ACCESS_KEY_ID',
                                secretKeyVariable: 'AWS_SECRET_ACCESS_KEY'
                            ]
                        ]) {
                            sh """
                                export DEPLOY_VERSION='${env.DEPLOY_VERSION}'
                                export AWS_HOST='${env.STAG_AWS_HOST}'
                                export AWS_USER='${env.AWS_USER}'
                                export AWS_DEPLOY_PATH='${env.AWS_DEPLOY_PATH}'
                                export AWS_REGION='${env.AWS_REGION}'
                                export ECR_REGISTRY='${env.ECR_REGISTRY}'
                                export ECR_REPOSITORY='${env.STAG_ECR_REPOSITORY}'
                                bash deploy-staging.sh
                            """
                        }
                    } else {
                        error "Unsupported branch: ${env.BRANCH_NAME}"
                    }
                }
            }
        }
    }
    post {
        always {
            script {
                echo 'Pipeline finished'
                echo 'Cleaning workspace'
                cleanWs()
            }
        }
        success {
            script {
                echo 'Build succeeded, finishing up'
            }
        }
        failure {
            script {
                echo 'Build failed'
            }
        }
    }
}
