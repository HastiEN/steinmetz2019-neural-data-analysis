function final_audit_rrr_phase4()
% Discovery-only full-model kernels for component interpretation and selection.
root=fileparts(fileparts(mfilename('fullpath')));base=fullfile(root,'data','processed','final_audit');
addpath(fullfile(root,'references','glmnet_matlab'));
load(fullfile(base,'rrr_bases.mat'),'Bfull');opts=glmnetSet(struct('alpha',.5,'lambda',.5));
folders=dir(fullfile(base,'*','kernel_bank.mat'));
for si=1:numel(folders)
 folder=folders(si).folder;target=fullfile(folder,'rrr_kernels_full.mat');if exist(target,'file');continue;end
 tic;d=load(fullfile(folder,'kernel_bank.mat'));f=load(fullfile(folder,'rrr_full.mat'));
 good=logical(f.predictable(:));odd=logical(d.discovery(:));Z=full(d.A(odd,:)*Bfull);
 Y=double(d.Y(odd,good));nr=f.full_rank(good);Wfull=zeros(size(Bfull,2),size(Y,2));intercepts=zeros(1,size(Y,2));
 for j=1:size(Y,2)
  fit=glmnet(Z,Y(:,j),'gaussian',opts);coef=full(glmnetCoef(fit,.5));
  Wfull(1:nr(j),j)=coef(2:nr(j)+1);intercepts(j)=coef(1);
 end
 K=Bfull*Wfull;cluster_ids=d.cluster_ids(good);original_ids=d.original_ids(good);baseline=d.baseline(good);
 save(target,'K','Wfull','intercepts','cluster_ids','original_ids','baseline','-v7');
 fprintf('%d/%d full discovery kernels: %s (%d cells, %.1fs)\n',si,numel(folders),folder,size(Y,2),toc);
end
end
