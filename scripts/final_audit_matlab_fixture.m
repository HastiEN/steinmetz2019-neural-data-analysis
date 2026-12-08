% Native reference fixtures and compatibility/performance probe.
root = fileparts(fileparts(mfilename('fullpath')));
native_version=version;native_release=version('-release');
assert(strcmp(native_release,'2024b'),'This submission is validated for MATLAB R2024b; do not silently relabel another release.');
addpath(fullfile(root,'references','steinmetz-et-al-2019','reducedRankRegression'));
addpath(fullfile(root,'references','glmnet_matlab'));
out = fullfile(root,'logs','final_audit'); if ~exist(out,'dir'); mkdir(out); end
rng(1729,'twister');
X1=randn(240,15); X2=randn(180,15);
Y1=randn(240,20)+X1*randn(15,20); Y2=randn(180,12)+X2*randn(15,12);
[a,b,R2]=CanonCor2all({Y1,Y2},{X1,X2});
K5=b(:,1:5)*a(:,1:5)';
gw=gausswin(30,3); gw=gw/sum(gw); gw(1:round(numel(gw)/2)-1)=0; gw=gw/sum(gw);
impulse=zeros(100,1); impulse(50)=1; smoothImpulse=conv2(gw,1,impulse,'same');
tN=(.0025:.005:1.9975)';
km=KernelModel('fixture',tN,[]);
events={[.503;1.207],[.653;1.407]}; values={[1;1],[1;-1]}; wins={[-.05,.4],[-.25,.025]};
for e=1:2
 es=KernelEventSeries(num2str(e),events{e},values{e},wins{e});
 pt=es.predictorTimes(.005); predVals=ceil((pt-es.window(1)+10e-9)/.005);
 for p=1:numel(unique(predVals))
  pr=zeros(size(pt));pr(predVals==p)=1;es.addPredictor(pr,.005);
 end
 km.addEventSeries(es);
end
km.generatePredictor(); design=km.A;
XG=randn(6000,75);YG=10+XG(:,1:10)*(1:10)'/2+randn(6000,1)*3;
opts=glmnetSet(struct('alpha',.5));
tic; fit=glmnet(XG,YG,'gaussian',opts); coef=full(glmnetCoef(fit,.5)); one_fit_seconds=toc;
tic;for j=1:10; fit=glmnet(XG,YG,'gaussian',opts);end; ten_fit_seconds=toc;
save(fullfile(out,'matlab_reference_fixture.mat'),'native_version','native_release','X1','X2','Y1','Y2','K5','R2','gw','impulse','smoothImpulse','tN','events','values','wins','design','XG','YG','coef','one_fit_seconds','ten_fit_seconds','-v7');
disp(struct('one_fit_seconds',one_fit_seconds,'ten_fit_seconds',ten_fit_seconds,'first_smoothed_nonzero',find(smoothImpulse>0,1)));
